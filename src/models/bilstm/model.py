"""Tier-2 Deep Sequence NLP models for Vietnamese ABSA (UIT-ViSFD).

Implements:
1. `AspectAwareBiLSTMAttention`:
   - Word Embedding + multi-scale Char-CNN subword encoder (Vietnamese OOV/teencode)
   - Spatial Dropout (channel-wise 1D embedding dropout) + optional word token dropout
   - 2-layer Bidirectional LSTM encoder with exact `pack_padded_sequence`
   - Multi-Head Self-Attention contextual refinement (Residual + LayerNorm + FFN)
   - Aspect-Specific Additive (Bahdanau) Attention Pooling with 10 learnable aspect queries
     producing strictly normalized `attention_weights: [B, 10, T]` (`sum == 1.0` over valid tokens)
   - Vectorized Per-Aspect Multi-Task Heads with Multi-Sample Dropout (Joint 4-class,
     auxiliary Aspect Detection binary head, auxiliary 3-class Polarity head)
2. `BiLSTMMaxPool`:
   - Controlled ablation baseline using identical embeddings + 2-layer BiLSTM encoder,
     replacing Self-Attention + Aspect-Specific Attention with Masked Max+Mean Pooling.

Provides unified `predict()`, `explain(text, preprocess_fn)`, `save_checkpoint()`,
and `load_checkpoint()` APIs consumed by training scripts, `demo-ui`, and `verifier`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.models.bilstm.vocab import CharVocab, PAD_IDX, UNK_IDX, WordVocab, tokenize_words

try:
    from src.config import ASPECTS, ID_TO_LABEL, LABEL_TO_ID
except Exception:
    ASPECTS = [
        "BATTERY",
        "CAMERA",
        "DESIGN",
        "FEATURES",
        "GENERAL",
        "PERFORMANCE",
        "PRICE",
        "SCREEN",
        "SER&ACC",
        "STORAGE",
    ]
    LABEL_TO_ID = {"None": 0, "Negative": 1, "Neutral": 2, "Positive": 3}
    ID_TO_LABEL = {0: "None", 1: "Negative", 2: "Neutral", 3: "Positive"}


def _apply_preprocess(text: str, preprocess_fn: Any = None) -> str:
    """Flexibly apply a preprocessor callable or object to raw Vietnamese text."""
    if preprocess_fn is None:
        try:
            from src.data import preprocess as pp_mod

            if hasattr(pp_mod, "preprocess_text") and callable(pp_mod.preprocess_text):
                return str(
                    pp_mod.preprocess_text(
                        text,
                        normalize_teencode=True,
                        word_segment=True,
                        map_emoji=True,
                        lowercase=False,
                    )
                )
            if hasattr(pp_mod, "VietnamesePreprocessor"):
                prep = pp_mod.VietnamesePreprocessor()
                res = prep.preprocess(text)
                if isinstance(res, dict):
                    return str(res.get("text_segmented") or res.get("text_norm") or text)
                return str(res)
        except Exception:
            return text.strip()
        return text.strip()

    if callable(preprocess_fn):
        res = preprocess_fn(text)
    elif hasattr(preprocess_fn, "preprocess") and callable(preprocess_fn.preprocess):
        res = preprocess_fn.preprocess(text)
    else:
        return text.strip()

    if isinstance(res, dict):
        for key in ("text_segmented", "word_segmented", "segmented", "text_norm", "text"):
            if key in res and isinstance(res[key], str):
                return res[key]
        return text.strip()
    return str(res)


class SpatialDropout1D(nn.Module):
    """Channel-wise Spatial Dropout over `[B, T, D]` sequence embeddings."""

    def __init__(self, p: float = 0.25) -> None:
        super().__init__()
        self.drop = nn.Dropout1d(p=p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop.p <= 0.0:
            return x
        return self.drop(x.transpose(1, 2)).transpose(1, 2)


class CharCNNEncoder(nn.Module):
    """Multi-scale 1D Character-CNN capturing Vietnamese subwords, diacritics & teencode."""

    def __init__(
        self,
        char_vocab_size: int,
        char_embed_dim: int = 32,
        kernel_sizes: Sequence[int] = (2, 3, 4),
        num_filters: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.char_embed_dim = int(char_embed_dim)
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        self.num_filters = int(num_filters)
        self.out_dim = self.num_filters * len(self.kernel_sizes)

        self.char_embedding = nn.Embedding(
            num_embeddings=char_vocab_size,
            embedding_dim=self.char_embed_dim,
            padding_idx=PAD_IDX,
        )
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=self.char_embed_dim,
                    out_channels=self.num_filters,
                    kernel_size=k,
                    padding=0,
                )
                for k in self.kernel_sizes
            ]
        )
        self.layer_norm = nn.LayerNorm(self.out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, char_ids: torch.Tensor, word_mask: torch.Tensor) -> torch.Tensor:
        """Encode character sequences `[B, T, W]` into word-level features `[B, T, out_dim]`."""
        bsz, seq_len, word_len = char_ids.shape
        flat_chars = char_ids.reshape(bsz * seq_len, word_len)
        flat_mask = word_mask.reshape(bsz * seq_len).bool()
        valid_indices = flat_mask.nonzero(as_tuple=False).squeeze(-1)

        out_flat = torch.zeros(
            bsz * seq_len,
            self.out_dim,
            dtype=self.char_embedding.weight.dtype,
            device=char_ids.device,
        )
        if valid_indices.numel() > 0:
            active_chars = flat_chars.index_select(0, valid_indices)
            max_k = max(self.kernel_sizes)
            if word_len < max_k:
                active_chars = F.pad(active_chars, (0, max_k - word_len), value=PAD_IDX)

            emb = self.char_embedding(active_chars)  # [N_valid, W, C]
            emb_t = emb.transpose(1, 2)  # [N_valid, C, W]

            pooled_feats = [F.relu(conv(emb_t)).max(dim=-1).values for conv in self.convs]
            active_out = torch.cat(pooled_feats, dim=-1)
            active_out = self.dropout(self.layer_norm(active_out))
            out_flat.index_copy_(0, valid_indices, active_out.to(out_flat.dtype))

        return out_flat.reshape(bsz, seq_len, self.out_dim)


class SelfAttentionRefinement(nn.Module):
    """Multi-Head Self-Attention contextual refinement block with Residual + LayerNorm."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        # Guarantee d_model is divisible by num_heads
        while d_model % num_heads != 0 and num_heads > 1:
            num_heads -= 1
        self.num_heads = num_heads
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Refine BiLSTM states `hidden: [B, T, D]` under boolean `mask: [B, T]`."""
        has_valid = mask.any(dim=1)  # [B]
        safe_mask = mask.clone()
        if not bool(has_valid.all()):
            safe_mask[~has_valid, 0] = True
        key_padding_mask = ~safe_mask  # True means ignore in PyTorch MHA

        attn_out, _ = self.mha(
            hidden,
            hidden,
            hidden,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(hidden + self.drop1(attn_out))
        x = self.norm2(x + self.drop2(self.ffn(x)))
        x = x * mask.unsqueeze(-1).to(x.dtype)
        return x


class AspectAdditiveAttentionPooling(nn.Module):
    """Aspect-Specific Additive (Bahdanau) Attention Pooling over contextual token states.

    Uses `A = 10` learnable aspect query vectors `q_1..q_10` and aspect scoring vectors
    `v_1..v_10` to compute masked token attention weights `alpha: [B, A, T]` where
    `sum_t alpha[b, a, t] == 1.0` strictly over valid (non-pad) tokens.
    """

    def __init__(
        self,
        d_model: int,
        num_aspects: int = 10,
        attn_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_aspects = int(num_aspects)
        self.attn_dim = int(attn_dim)

        self.w_h = nn.Linear(self.d_model, self.attn_dim, bias=False)
        self.w_q = nn.Linear(self.attn_dim, self.attn_dim, bias=True)
        self.aspect_queries = nn.Parameter(torch.empty(self.num_aspects, self.attn_dim))
        self.v = nn.Parameter(torch.empty(self.num_aspects, self.attn_dim))
        self.attn_dropout = nn.Dropout(dropout)

        nn.init.orthogonal_(self.aspect_queries)
        nn.init.xavier_uniform_(self.v)

    def forward(
        self,
        hidden: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute aspect-specific context vectors `[B, A, D]` and weights `[B, A, T]`."""
        # hidden: [B, T, D], mask: [B, T] (True = valid token, False = PAD)
        h_proj = self.w_h(hidden)  # [B, T, attn_dim]
        q_proj = self.w_q(self.aspect_queries)  # [A, attn_dim]

        # Additive Bahdanau alignment: [B, A, T, attn_dim]
        combined = torch.tanh(h_proj.unsqueeze(1) + q_proj.unsqueeze(0).unsqueeze(2))
        energy = torch.einsum("batd,ad->bat", combined, self.v)  # [B, A, T]

        # Compute masked softmax in float32 for strict numerical normalization under AMP
        energy_f32 = energy.float()
        valid_mask = mask.unsqueeze(1)  # [B, 1, T]
        has_valid = mask.any(dim=1, keepdim=True)  # [B, 1]

        safe_mask = valid_mask.clone()
        if not bool(has_valid.all()):
            safe_mask[:, :, 0] = safe_mask[:, :, 0] | (~has_valid)

        energy_f32 = energy_f32.masked_fill(~safe_mask, -1e9)
        alpha = torch.softmax(energy_f32, dim=-1)  # [B, A, T]

        # Zero out padding strictly and re-normalize over valid tokens
        alpha = alpha * valid_mask.float()
        denom = alpha.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        alpha = torch.where(has_valid.unsqueeze(1), alpha / denom, alpha)

        # Apply attention dropout ONLY for context aggregation during training;
        # always return clean normalized `alpha` for interpretability & verification.
        alpha_for_ctx = self.attn_dropout(alpha) if self.training else alpha
        context = torch.bmm(alpha_for_ctx.to(hidden.dtype), hidden)  # [B, A, D]
        return context, alpha


class PerAspectMultiTaskHead(nn.Module):
    """Vectorized Per-Aspect Multi-Task Classification Head with Multi-Sample Dropout.

    Outputs:
      - `logits`: `[B, A, 4]` (Joint 4-class: 0=None, 1=Neg, 2=Neu, 3=Pos)
      - `ad_logits`: `[B, A]` (Auxiliary binary Aspect Detection head)
      - `pol_logits`: `[B, A, 3]` (Auxiliary 3-class Polarity head)
    """

    def __init__(
        self,
        in_dim: int,
        num_aspects: int = 10,
        head_hidden_dim: int = 128,
        dropout: float = 0.35,
        num_ms_dropout: int = 5,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_aspects = int(num_aspects)
        self.head_hidden_dim = int(head_hidden_dim)

        self.input_norm = nn.LayerNorm(self.in_dim)

        # Independent bottleneck MLP per aspect (vectorized)
        self.w1 = nn.Parameter(torch.empty(self.num_aspects, self.in_dim, self.head_hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(self.num_aspects, self.head_hidden_dim))
        self.hidden_norm = nn.LayerNorm(self.head_hidden_dim)

        # Multi-Sample Dropout branches
        self.ms_dropouts = nn.ModuleList(
            [nn.Dropout(dropout) for _ in range(max(1, int(num_ms_dropout)))]
        )

        # Joint 4-class head per aspect
        self.w_joint = nn.Parameter(torch.empty(self.num_aspects, self.head_hidden_dim, 4))
        self.b_joint = nn.Parameter(torch.zeros(self.num_aspects, 4))

        # Auxiliary binary Aspect Detection head per aspect
        self.w_ad = nn.Parameter(torch.empty(self.num_aspects, self.head_hidden_dim))
        self.b_ad = nn.Parameter(torch.zeros(self.num_aspects))

        # Auxiliary 3-class Polarity head per aspect
        self.w_pol = nn.Parameter(torch.empty(self.num_aspects, self.head_hidden_dim, 3))
        self.b_pol = nn.Parameter(torch.zeros(self.num_aspects, 3))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for a in range(self.num_aspects):
            nn.init.xavier_uniform_(self.w1[a])
            nn.init.xavier_uniform_(self.w_joint[a])
            nn.init.xavier_uniform_(self.w_pol[a])
        nn.init.xavier_uniform_(self.w_ad)

    def forward(self, aspect_repr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map `[B, A, in_dim]` to `(joint_logits, ad_logits, pol_logits)`."""
        x = self.input_norm(aspect_repr)
        h = torch.einsum("bad,adh->bah", x, self.w1) + self.b1.unsqueeze(0)
        h = F.gelu(self.hidden_norm(h))

        joint_sum = None
        ad_sum = None
        pol_sum = None
        for drop in self.ms_dropouts:
            hd = drop(h)
            j = torch.einsum("bah,ahc->bac", hd, self.w_joint) + self.b_joint.unsqueeze(0)
            a_out = torch.einsum("bah,ah->ba", hd, self.w_ad) + self.b_ad.unsqueeze(0)
            p_out = torch.einsum("bah,ahc->bac", hd, self.w_pol) + self.b_pol.unsqueeze(0)
            joint_sum = j if joint_sum is None else joint_sum + j
            ad_sum = a_out if ad_sum is None else ad_sum + a_out
            pol_sum = p_out if pol_sum is None else pol_sum + p_out

        n = float(len(self.ms_dropouts))
        return joint_sum / n, ad_sum / n, pol_sum / n


class _BaseBiLSTMABSA(nn.Module):
    """Base class implementing shared BiLSTM encoding, decoding, explain & checkpoint I/O."""

    model_type: str = "bilstm_base"

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 200,
        char_vocab_size: Optional[int] = None,
        use_char_cnn: bool = True,
        char_embed_dim: int = 32,
        char_kernel_sizes: Sequence[int] = (2, 3, 4),
        char_num_filters: int = 32,
        hidden_dim: int = 192,
        num_layers: int = 2,
        dropout: float = 0.35,
        emb_dropout: float = 0.25,
        word_token_dropout: float = 0.05,
        head_hidden_dim: int = 128,
        num_ms_dropout: int = 5,
        max_len: int = 160,
        max_word_len: int = 16,
        aspects: Optional[Sequence[str]] = None,
        pretrained_embeddings: Optional[np.ndarray] = None,
        none_thresholds: Optional[Sequence[float]] = None,
        ensemble_beta: float = 0.30,
    ) -> None:
        super().__init__()
        self.aspects: List[str] = list(aspects) if aspects is not None else list(ASPECTS)
        self.num_aspects = len(self.aspects)

        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.use_char_cnn = bool(use_char_cnn and char_vocab_size is not None and char_vocab_size > 2)
        self.char_vocab_size = int(char_vocab_size) if char_vocab_size is not None else 0
        self.char_embed_dim = int(char_embed_dim)
        self.char_kernel_sizes = tuple(int(k) for k in char_kernel_sizes)
        self.char_num_filters = int(char_num_filters)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout_rate = float(dropout)
        self.emb_dropout_rate = float(emb_dropout)
        self.word_token_dropout = float(word_token_dropout)
        self.head_hidden_dim = int(head_hidden_dim)
        self.num_ms_dropout = int(num_ms_dropout)
        self.max_len = int(max_len)
        self.max_word_len = int(max_word_len)
        self.ensemble_beta = float(ensemble_beta)
        self.none_thresholds: List[float] = (
            [float(t) for t in none_thresholds]
            if none_thresholds is not None
            else [0.5] * self.num_aspects
        )

        # Attached vocabularies for self-contained inference/explain/save
        self.word_vocab: Optional[WordVocab] = None
        self.char_vocab: Optional[CharVocab] = None

        # Word embedding layer
        self.word_embedding = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.embed_dim,
            padding_idx=PAD_IDX,
        )
        if pretrained_embeddings is not None:
            weight_tensor = torch.as_tensor(pretrained_embeddings, dtype=torch.float32)
            if weight_tensor.shape != (self.vocab_size, self.embed_dim):
                raise ValueError(
                    f"Pretrained embedding shape {tuple(weight_tensor.shape)} != "
                    f"expected ({self.vocab_size}, {self.embed_dim})"
                )
            with torch.no_grad():
                self.word_embedding.weight.copy_(weight_tensor)
                self.word_embedding.weight[PAD_IDX].zero_()

        # Optional Char-CNN branch
        if self.use_char_cnn:
            self.char_cnn: Optional[CharCNNEncoder] = CharCNNEncoder(
                char_vocab_size=self.char_vocab_size,
                char_embed_dim=self.char_embed_dim,
                kernel_sizes=self.char_kernel_sizes,
                num_filters=self.char_num_filters,
                dropout=min(0.25, self.emb_dropout_rate),
            )
            lstm_in_dim = self.embed_dim + self.char_cnn.out_dim
        else:
            self.char_cnn = None
            lstm_in_dim = self.embed_dim

        self.spatial_dropout = SpatialDropout1D(p=self.emb_dropout_rate)
        self.lstm = nn.LSTM(
            input_size=lstm_in_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.dropout_rate if self.num_layers > 1 else 0.0,
        )
        self.encoder_out_dim = 2 * self.hidden_dim
        self.encoder_dropout = nn.Dropout(self.dropout_rate)

    def _encode_sequence(
        self,
        word_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        char_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Embed tokens + optional Char-CNN and run packed 2-layer BiLSTM."""
        if mask is None:
            mask = word_ids.ne(PAD_IDX)
        else:
            mask = mask.bool()

        # Mild word-level token dropout during training (replaces random non-pad words with <UNK>)
        ids_in = word_ids
        if self.training and self.word_token_dropout > 0.0:
            drop_mask = (torch.rand_like(word_ids.float()) < self.word_token_dropout) & mask
            ids_in = torch.where(drop_mask, torch.full_like(word_ids, UNK_IDX), word_ids)

        word_emb = self.word_embedding(ids_in)  # [B, T, E]
        if self.char_cnn is not None and char_ids is not None:
            char_feat = self.char_cnn(char_ids, mask)  # [B, T, C_out]
            emb = torch.cat([word_emb, char_feat], dim=-1)
        elif self.char_cnn is not None:
            # Graceful zero fallback if caller omits char_ids
            zeros = torch.zeros(
                word_emb.shape[0],
                word_emb.shape[1],
                self.char_cnn.out_dim,
                dtype=word_emb.dtype,
                device=word_emb.device,
            )
            emb = torch.cat([word_emb, zeros], dim=-1)
        else:
            emb = word_emb

        emb = self.spatial_dropout(emb)

        # Exact packed-sequence BiLSTM so padding never pollutes backward hidden states
        seq_len = word_ids.shape[1]
        lengths = mask.long().sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        hidden, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=seq_len)
        hidden = self.encoder_dropout(hidden)
        hidden = hidden * mask.unsqueeze(-1).to(hidden.dtype)
        return hidden, mask

    def compute_probabilities(
        self,
        outputs: Dict[str, Optional[torch.Tensor]],
        ensemble_beta: Optional[float] = None,
    ) -> torch.Tensor:
        """Compute calibrated `[B, A, 4]` probabilities combining joint + decomposed heads."""
        beta = self.ensemble_beta if ensemble_beta is None else float(ensemble_beta)
        joint_logits = outputs["logits"].float()  # [B, A, 4]
        p_joint = torch.softmax(joint_logits, dim=-1)

        if beta <= 0.0 or outputs.get("ad_logits") is None or outputs.get("pol_logits") is None:
            return p_joint

        p_ad = torch.sigmoid(outputs["ad_logits"].float())  # [B, A]
        p_pol = torch.softmax(outputs["pol_logits"].float(), dim=-1)  # [B, A, 3]
        p_decomp = torch.cat(
            [(1.0 - p_ad).unsqueeze(-1), p_ad.unsqueeze(-1) * p_pol],
            dim=-1,
        )  # [B, A, 4]
        probs = (1.0 - beta) * p_joint + beta * p_decomp
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return probs

    @staticmethod
    def decode_predictions(
        probs: np.ndarray,
        none_thresholds: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Decode `[N, A, 4]` probabilities into `[N, A]` class IDs using per-aspect thresholds.

        For each aspect `a`:
          - `p_active = 1.0 - probs[:, a, 0]`
          - if `p_active < none_thresholds[a]`: predict `0` (`None`)
          - else: predict `1 + argmax(probs[:, a, 1:4])` (`Negative`, `Neutral`, `Positive`).
        """
        n_samples, n_aspects, _ = probs.shape
        if none_thresholds is None:
            thresholds = [0.5] * n_aspects
        else:
            thresholds = [float(t) for t in none_thresholds]

        preds = np.zeros((n_samples, n_aspects), dtype=np.int64)
        for a in range(n_aspects):
            p_active = 1.0 - probs[:, a, 0]
            active_mask = p_active >= thresholds[a]
            if np.any(active_mask):
                pol_best = 1 + np.argmax(probs[active_mask, a, 1:4], axis=-1)
                preds[active_mask, a] = pol_best
        return preds

    def attach_vocabs(
        self,
        word_vocab: WordVocab,
        char_vocab: Optional[CharVocab] = None,
    ) -> None:
        self.word_vocab = word_vocab
        self.char_vocab = char_vocab

    def _encode_batch_texts(
        self,
        texts: Sequence[str],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], List[List[str]]]:
        if self.word_vocab is None:
            raise RuntimeError("Model has no attached `word_vocab`. Load from checkpoint or call `attach_vocabs`.")

        tokenized_display: List[List[str]] = []
        word_id_seqs: List[List[int]] = []
        char_id_seqs: List[List[List[int]]] = []

        for text in texts:
            disp_toks = tokenize_words(text, lowercase=False)[: self.max_len]
            if not disp_toks:
                disp_toks = ["<UNK>"]
            tokenized_display.append(disp_toks)
            word_id_seqs.append(self.word_vocab.encode_tokens(disp_toks, max_len=self.max_len))
            if self.use_char_cnn and self.char_vocab is not None:
                char_id_seqs.append(
                    self.char_vocab.encode_tokens(
                        disp_toks, max_len=self.max_len, max_word_len=self.max_word_len
                    )
                )

        batch_max_len = max(len(s) for s in word_id_seqs)
        bsz = len(word_id_seqs)

        word_tensor = torch.full((bsz, batch_max_len), PAD_IDX, dtype=torch.long, device=device)
        mask_tensor = torch.zeros((bsz, batch_max_len), dtype=torch.bool, device=device)
        for i, seq in enumerate(word_id_seqs):
            L = len(seq)
            word_tensor[i, :L] = torch.tensor(seq, dtype=torch.long, device=device)
            mask_tensor[i, :L] = True

        char_tensor: Optional[torch.Tensor] = None
        if self.use_char_cnn and self.char_vocab is not None:
            char_tensor = torch.full(
                (bsz, batch_max_len, self.max_word_len),
                PAD_IDX,
                dtype=torch.long,
                device=device,
            )
            for i, cseq in enumerate(char_id_seqs):
                L = len(cseq)
                char_tensor[i, :L, :] = torch.tensor(cseq, dtype=torch.long, device=device)

        return word_tensor, mask_tensor, char_tensor, tokenized_display

    @torch.no_grad()
    def predict(
        self,
        texts: Sequence[str],
        preprocess_fn: Any = None,
        batch_size: int = 64,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch inference returning `(y_pred [N, 10], y_prob [N, 10, 4])`."""
        self.eval()
        dev = torch.device(device) if device is not None else next(self.parameters()).device
        if preprocess_fn is not None:
            proc_texts = [_apply_preprocess(t, preprocess_fn) for t in texts]
        else:
            proc_texts = list(texts)

        all_probs: List[np.ndarray] = []
        for start in range(0, len(proc_texts), batch_size):
            batch_texts = proc_texts[start : start + batch_size]
            word_ids, mask, char_ids, _ = self._encode_batch_texts(batch_texts, dev)
            outputs = self.forward(word_ids=word_ids, mask=mask, char_ids=char_ids)
            probs = self.compute_probabilities(outputs).cpu().numpy()
            all_probs.append(probs)

        if not all_probs:
            return np.zeros((0, self.num_aspects), dtype=np.int64), np.zeros(
                (0, self.num_aspects, 4), dtype=np.float32
            )

        y_prob = np.concatenate(all_probs, axis=0)
        y_pred = self.decode_predictions(y_prob, self.none_thresholds)
        return y_pred, y_prob

    @torch.no_grad()
    def explain(
        self,
        text: str,
        preprocess_fn: Any = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Dict[str, Any]:
        """Run single-review prediction + per-aspect token attention explanation.

        Returns:
            ```python
            {
                "tokens": [str, ...],
                "predictions": {
                    aspect: {
                        "label": str,
                        "label_id": int,
                        "confidence": float,
                        "probs": [4 floats],
                    }
                },
                "attention_weights": {
                    aspect: [float per token]  # sums to 1.0 over tokens
                },
                "model_type": str,
                "has_learned_attention": bool,
                "latency_ms": float,
            }
            ```
        """
        t0 = time.perf_counter()
        self.eval()
        dev = torch.device(device) if device is not None else next(self.parameters()).device

        segmented_text = _apply_preprocess(text, preprocess_fn)
        word_ids, mask, char_ids, display_tokens_batch = self._encode_batch_texts(
            [segmented_text], dev
        )
        tokens = display_tokens_batch[0]
        n_tok = len(tokens)

        outputs = self.forward(word_ids=word_ids, mask=mask, char_ids=char_ids)
        probs = self.compute_probabilities(outputs)[0].cpu().numpy()  # [10, 4]
        pred_ids = self.decode_predictions(probs[None, :, :], self.none_thresholds)[0]  # [10]

        attn_tensor = outputs.get("attention_weights")
        if attn_tensor is not None:
            attn_np = attn_tensor[0, :, :n_tok].detach().cpu().numpy().astype(np.float64)
            has_learned = True
        else:
            # Uniform fallback for pooling-only ablation model (`BiLSTMMaxPool`)
            attn_np = np.full((self.num_aspects, n_tok), 1.0 / max(n_tok, 1), dtype=np.float64)
            has_learned = False

        # Ensure strict floating-point normalization over displayed tokens
        attention_dict: Dict[str, List[float]] = {}
        for a, aspect in enumerate(self.aspects):
            row = np.maximum(attn_np[a], 0.0)
            row_sum = float(row.sum())
            if row_sum > 0.0:
                row = row / row_sum
            else:
                row = np.full(n_tok, 1.0 / max(n_tok, 1), dtype=np.float64)
            attention_dict[aspect] = [float(w) for w in row]

        predictions_dict: Dict[str, Dict[str, Any]] = {}
        for a, aspect in enumerate(self.aspects):
            pid = int(pred_ids[a])
            p_vec = [float(x) for x in probs[a]]
            predictions_dict[aspect] = {
                "label": ID_TO_LABEL[pid],
                "label_id": pid,
                "confidence": float(probs[a, pid]),
                "probs": p_vec,
            }

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "tokens": tokens,
            "predictions": predictions_dict,
            "attention_weights": attention_dict,
            "model_type": self.model_type,
            "has_learned_attention": has_learned,
            "latency_ms": round(float(latency_ms), 3),
        }

    def get_config(self) -> Dict[str, Any]:
        return {
            "model_type": self.model_type,
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
            "char_vocab_size": self.char_vocab_size,
            "use_char_cnn": self.use_char_cnn,
            "char_embed_dim": self.char_embed_dim,
            "char_kernel_sizes": list(self.char_kernel_sizes),
            "char_num_filters": self.char_num_filters,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout_rate,
            "emb_dropout": self.emb_dropout_rate,
            "word_token_dropout": self.word_token_dropout,
            "head_hidden_dim": self.head_hidden_dim,
            "num_ms_dropout": self.num_ms_dropout,
            "max_len": self.max_len,
            "max_word_len": self.max_word_len,
            "aspects": self.aspects,
            "none_thresholds": [float(t) for t in self.none_thresholds],
            "ensemble_beta": float(self.ensemble_beta),
        }

    def save_checkpoint(self, save_dir: Union[str, Path]) -> Path:
        """Save model weights, architecture config, thresholds, and vocabularies."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save CPU state_dict cleanly
        cpu_state = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        torch.save(cpu_state, out_dir / "model.pt")

        with (out_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(self.get_config(), f, ensure_ascii=False, indent=2)

        if self.word_vocab is not None:
            self.word_vocab.save(out_dir / "word_vocab.json")
        if self.char_vocab is not None:
            self.char_vocab.save(out_dir / "char_vocab.json")

        return out_dir

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_dir: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
    ) -> "_BaseBiLSTMABSA":
        return load_checkpoint(checkpoint_dir=checkpoint_dir, device=device)


class AspectAwareBiLSTMAttention(_BaseBiLSTMABSA):
    """Signature Tier-2 Pure-NLP model: BiLSTM + Self-Attention + Aspect-Specific Attention.

    Each of the 10 UIT-ViSFD aspects has its own learnable Bahdanau query vector
    attending over refined BiLSTM token representations, enabling both higher Joint F1
    on contrasting multi-aspect reviews and faithful per-aspect token heatmaps.
    """

    model_type: str = "bilstm_attention"

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 200,
        char_vocab_size: Optional[int] = None,
        use_char_cnn: bool = True,
        char_embed_dim: int = 32,
        char_kernel_sizes: Sequence[int] = (2, 3, 4),
        char_num_filters: int = 32,
        hidden_dim: int = 192,
        num_layers: int = 2,
        num_heads: int = 4,
        attn_dim: int = 128,
        dropout: float = 0.35,
        emb_dropout: float = 0.25,
        attn_dropout: float = 0.15,
        word_token_dropout: float = 0.05,
        head_hidden_dim: int = 128,
        num_ms_dropout: int = 5,
        max_len: int = 160,
        max_word_len: int = 16,
        aspects: Optional[Sequence[str]] = None,
        pretrained_embeddings: Optional[np.ndarray] = None,
        none_thresholds: Optional[Sequence[float]] = None,
        ensemble_beta: float = 0.30,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            char_vocab_size=char_vocab_size,
            use_char_cnn=use_char_cnn,
            char_embed_dim=char_embed_dim,
            char_kernel_sizes=char_kernel_sizes,
            char_num_filters=char_num_filters,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            emb_dropout=emb_dropout,
            word_token_dropout=word_token_dropout,
            head_hidden_dim=head_hidden_dim,
            num_ms_dropout=num_ms_dropout,
            max_len=max_len,
            max_word_len=max_word_len,
            aspects=aspects,
            pretrained_embeddings=pretrained_embeddings,
            none_thresholds=none_thresholds,
            ensemble_beta=ensemble_beta,
        )
        self.num_heads = int(num_heads)
        self.attn_dim = int(attn_dim)
        self.attn_dropout_rate = float(attn_dropout)

        self.self_attention = SelfAttentionRefinement(
            d_model=self.encoder_out_dim,
            num_heads=self.num_heads,
            dropout=self.attn_dropout_rate,
        )
        self.aspect_attention = AspectAdditiveAttentionPooling(
            d_model=self.encoder_out_dim,
            num_aspects=self.num_aspects,
            attn_dim=self.attn_dim,
            dropout=self.attn_dropout_rate,
        )
        # Route each aspect head strictly through its aspect-specific context vector c_a
        # so gradient supervision directly sharpens per-aspect token attention!
        self.heads = PerAspectMultiTaskHead(
            in_dim=self.encoder_out_dim,
            num_aspects=self.num_aspects,
            head_hidden_dim=self.head_hidden_dim,
            dropout=self.dropout_rate,
            num_ms_dropout=self.num_ms_dropout,
        )

    def forward(
        self,
        word_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        char_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Forward pass returning logits `[B, 10, 4]` and `attention_weights [B, 10, T]`."""
        hidden, valid_mask = self._encode_sequence(word_ids, mask=mask, char_ids=char_ids)
        refined = self.self_attention(hidden, valid_mask)
        aspect_ctx, attn_weights = self.aspect_attention(refined, valid_mask)
        joint_logits, ad_logits, pol_logits = self.heads(aspect_ctx)
        return {
            "logits": joint_logits,
            "ad_logits": ad_logits,
            "pol_logits": pol_logits,
            "attention_weights": attn_weights,
        }

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "num_heads": self.num_heads,
                "attn_dim": self.attn_dim,
                "attn_dropout": self.attn_dropout_rate,
            }
        )
        return cfg


class BiLSTMMaxPool(_BaseBiLSTMABSA):
    """Ablation Tier-2 baseline: 2-layer BiLSTM + Masked Max & Mean Pooling (no attention)."""

    model_type: str = "bilstm_maxpool"

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 200,
        char_vocab_size: Optional[int] = None,
        use_char_cnn: bool = True,
        char_embed_dim: int = 32,
        char_kernel_sizes: Sequence[int] = (2, 3, 4),
        char_num_filters: int = 32,
        hidden_dim: int = 192,
        num_layers: int = 2,
        dropout: float = 0.35,
        emb_dropout: float = 0.25,
        word_token_dropout: float = 0.05,
        head_hidden_dim: int = 128,
        num_ms_dropout: int = 5,
        max_len: int = 160,
        max_word_len: int = 16,
        aspects: Optional[Sequence[str]] = None,
        pretrained_embeddings: Optional[np.ndarray] = None,
        none_thresholds: Optional[Sequence[float]] = None,
        ensemble_beta: float = 0.30,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            char_vocab_size=char_vocab_size,
            use_char_cnn=use_char_cnn,
            char_embed_dim=char_embed_dim,
            char_kernel_sizes=char_kernel_sizes,
            char_num_filters=char_num_filters,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            emb_dropout=emb_dropout,
            word_token_dropout=word_token_dropout,
            head_hidden_dim=head_hidden_dim,
            num_ms_dropout=num_ms_dropout,
            max_len=max_len,
            max_word_len=max_word_len,
            aspects=aspects,
            pretrained_embeddings=pretrained_embeddings,
            none_thresholds=none_thresholds,
            ensemble_beta=ensemble_beta,
        )
        # Pooled vector concatenates masked max-pool + masked mean-pool => 4 * hidden_dim
        self.heads = PerAspectMultiTaskHead(
            in_dim=2 * self.encoder_out_dim,
            num_aspects=self.num_aspects,
            head_hidden_dim=self.head_hidden_dim,
            dropout=self.dropout_rate,
            num_ms_dropout=self.num_ms_dropout,
        )

    def forward(
        self,
        word_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        char_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Forward pass using masked Max + Mean pooling (returns `attention_weights=None`)."""
        hidden, valid_mask = self._encode_sequence(word_ids, mask=mask, char_ids=char_ids)

        mask_f = valid_mask.unsqueeze(-1).to(hidden.dtype)
        lengths = mask_f.sum(dim=1).clamp(min=1.0)
        mean_pool = (hidden * mask_f).sum(dim=1) / lengths  # [B, 2*H]

        has_valid = valid_mask.any(dim=1, keepdim=True)  # [B, 1]
        masked_for_max = hidden.masked_fill(~valid_mask.unsqueeze(-1), -1e4)
        max_pool = masked_for_max.max(dim=1).values
        max_pool = torch.where(has_valid, max_pool, torch.zeros_like(max_pool))

        pooled = torch.cat([max_pool, mean_pool], dim=-1)  # [B, 4*H]
        aspect_repr = pooled.unsqueeze(1).expand(-1, self.num_aspects, -1)
        joint_logits, ad_logits, pol_logits = self.heads(aspect_repr)

        return {
            "logits": joint_logits,
            "ad_logits": ad_logits,
            "pol_logits": pol_logits,
            "attention_weights": None,
        }


def save_checkpoint(model: _BaseBiLSTMABSA, save_dir: Union[str, Path]) -> Path:
    """Module-level checkpoint saver."""
    return model.save_checkpoint(save_dir)


def load_checkpoint(
    checkpoint_dir: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
) -> _BaseBiLSTMABSA:
    """Load `AspectAwareBiLSTMAttention` or `BiLSTMMaxPool` from a checkpoint directory."""
    ckpt_dir = Path(checkpoint_dir)
    cfg_path = ckpt_dir / "config.json"
    weights_path = ckpt_dir / "model.pt"

    if not cfg_path.exists() or not weights_path.exists():
        raise FileNotFoundError(
            f"Incomplete BiLSTM checkpoint in {ckpt_dir} (missing config.json or model.pt)"
        )

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    model_type = cfg.get("model_type", "bilstm_attention")
    common_kwargs = {
        "vocab_size": cfg["vocab_size"],
        "embed_dim": cfg["embed_dim"],
        "char_vocab_size": cfg.get("char_vocab_size"),
        "use_char_cnn": cfg.get("use_char_cnn", True),
        "char_embed_dim": cfg.get("char_embed_dim", 32),
        "char_kernel_sizes": tuple(cfg.get("char_kernel_sizes", [2, 3, 4])),
        "char_num_filters": cfg.get("char_num_filters", 32),
        "hidden_dim": cfg.get("hidden_dim", 192),
        "num_layers": cfg.get("num_layers", 2),
        "dropout": cfg.get("dropout", 0.35),
        "emb_dropout": cfg.get("emb_dropout", 0.25),
        "word_token_dropout": cfg.get("word_token_dropout", 0.05),
        "head_hidden_dim": cfg.get("head_hidden_dim", 128),
        "num_ms_dropout": cfg.get("num_ms_dropout", 5),
        "max_len": cfg.get("max_len", 160),
        "max_word_len": cfg.get("max_word_len", 16),
        "aspects": cfg.get("aspects", ASPECTS),
        "none_thresholds": cfg.get("none_thresholds"),
        "ensemble_beta": cfg.get("ensemble_beta", 0.30),
    }

    if model_type == "bilstm_maxpool":
        model: _BaseBiLSTMABSA = BiLSTMMaxPool(**common_kwargs)
    else:
        model = AspectAwareBiLSTMAttention(
            **common_kwargs,
            num_heads=cfg.get("num_heads", 4),
            attn_dim=cfg.get("attn_dim", 128),
            attn_dropout=cfg.get("attn_dropout", 0.15),
        )

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    try:
        state_dict = torch.load(weights_path, map_location=dev, weights_only=True)
    except TypeError:
        state_dict = torch.load(weights_path, map_location=dev)
    model.load_state_dict(state_dict)

    word_vocab_path = ckpt_dir / "word_vocab.json"
    char_vocab_path = ckpt_dir / "char_vocab.json"
    word_vocab = WordVocab.load(word_vocab_path) if word_vocab_path.exists() else None
    char_vocab = CharVocab.load(char_vocab_path) if char_vocab_path.exists() else None
    if word_vocab is not None:
        model.attach_vocabs(word_vocab=word_vocab, char_vocab=char_vocab)

    model.to(dev)
    model.eval()
    return model
