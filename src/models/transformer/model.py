"""Tier 3 Pre-trained Vietnamese Transformer ABSA model (PhoBERT / XLM-R).

Implements `PhoBERTMultiTaskABSA` featuring:
1. Configurable backbone (`vinai/phobert-base-v2` primary, `xlm-roberta-base` supported).
2. Last-4-Layer Weighted Pooling across Transformer hidden states.
3. Aspect-Specific Attention Pooling (10 learnable aspect query vectors attending
   over sequence hidden states for both higher accuracy and per-aspect token-level
   interpretability).
4. Multi-Task Heads:
   - Aspect Detection Head (10 binary logits, BCEWithLogitsLoss)
   - Sentiment Polarity Head (10 x 3 logits, masked class-balanced CE/Focal Loss)
   - Joint 4-Class Head (10 x 4 logits, Multi-Sample Dropout x5 + class-balanced Focal/CE)
   Combined loss: L = L_joint + 0.5 * L_ad + 0.5 * L_pol.
5. Unified calibrated 4-class probabilities `[B, 10, 4]` and per-aspect Dev threshold decoding.
6. Ablation mode `mode="vanilla"` (CLS-only single 4-class head) for controlled comparison.
7. Clean `explain()`, `predict()`, `save_checkpoint()`, and `load_checkpoint()` APIs.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union


def ensure_valid_ca_bundle() -> None:
    """Fix broken Windows SSL/Requests CA env vars pointing to missing paths using certifi."""
    try:
        import certifi

        ca_path = certifi.where()
    except Exception:
        ca_path = None
    for var in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE"):
        val = os.environ.get(var)
        if val and not os.path.exists(val):
            if ca_path and os.path.exists(ca_path):
                os.environ[var] = ca_path
            else:
                os.environ.pop(var, None)


ensure_valid_ca_bundle()

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

try:
    from src.config import ASPECTS, ID_TO_LABEL, LABEL_TO_ID, NUM_ASPECTS
except Exception:
    ASPECTS: List[str] = [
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
    NUM_ASPECTS: int = len(ASPECTS)
    LABEL_TO_ID: Dict[str, int] = {
        "None": 0,
        "Negative": 1,
        "Neutral": 2,
        "Positive": 3,
    }
    ID_TO_LABEL: Dict[int, str] = {
        0: "None",
        1: "Negative",
        2: "Neutral",
        3: "Positive",
    }


SPECIAL_TOKENS_SET = {
    "<s>",
    "</s>",
    "<pad>",
    "<unk>",
    "[CLS]",
    "[SEP]",
    "[PAD]",
    "[UNK]",
    "<mask>",
}


def is_phobert_backbone(backbone_name: str) -> bool:
    """Return True if the backbone expects word-segmented Vietnamese text (PhoBERT)."""
    name = (backbone_name or "").lower()
    return "phobert" in name


def merge_subword_attention(
    tokens: Sequence[str],
    attention_matrix: np.ndarray,
    special_tokens: Optional[set] = None,
) -> Tuple[List[str], np.ndarray]:
    """Merge BPE/SentencePiece/WordPiece subwords into whole words and aggregate attention.

    Handles:
    - PhoBERT fastBPE (`@@` suffix indicates continuation into the next token)
    - XLM-R / SentencePiece (`▁` prefix indicates start of a new word)
    - WordPiece (`##` prefix indicates continuation of previous word)

    Args:
        tokens: Sequence of non-pad subword token strings of length `T`.
        attention_matrix: Float array of shape `[num_aspects, T]` (already masked to non-pad).
        special_tokens: Optional set of special token strings to exclude from word-level view.

    Returns:
        (words, word_attention) where `words` has length `W` and `word_attention`
        has shape `[num_aspects, W]` with each row re-normalized to sum to 1.0
        (when `W > 0`).
    """
    special = special_tokens if special_tokens is not None else SPECIAL_TOKENS_SET
    num_aspects = attention_matrix.shape[0]
    if len(tokens) == 0:
        return [], np.zeros((num_aspects, 0), dtype=np.float32)

    # Detect tokenizer convention
    has_fastbpe = any(tok.endswith("@@") for tok in tokens)
    has_spm = any(tok.startswith("▁") for tok in tokens)
    has_wordpiece = any(tok.startswith("##") for tok in tokens)

    words: List[str] = []
    word_weights: List[np.ndarray] = []

    if has_fastbpe or (not has_spm and not has_wordpiece):
        # PhoBERT fastBPE style: token ending with '@@' merges with following token(s)
        cur_word = ""
        cur_vec = np.zeros((num_aspects,), dtype=np.float64)
        building = False
        for idx, tok in enumerate(tokens):
            if tok in special:
                if building and cur_word:
                    words.append(cur_word)
                    word_weights.append(cur_vec)
                    cur_word = ""
                    cur_vec = np.zeros((num_aspects,), dtype=np.float64)
                    building = False
                continue
            vec = attention_matrix[:, idx].astype(np.float64)
            if tok.endswith("@@"):
                cur_word += tok[:-2]
                cur_vec += vec
                building = True
            else:
                if building:
                    cur_word += tok
                    cur_vec += vec
                    words.append(cur_word)
                    word_weights.append(cur_vec)
                    cur_word = ""
                    cur_vec = np.zeros((num_aspects,), dtype=np.float64)
                    building = False
                else:
                    words.append(tok)
                    word_weights.append(vec)
        if building and cur_word:
            words.append(cur_word)
            word_weights.append(cur_vec)
    elif has_spm:
        # SentencePiece (XLM-R): '▁' begins a new word
        for idx, tok in enumerate(tokens):
            if tok in special:
                continue
            vec = attention_matrix[:, idx].astype(np.float64)
            if tok.startswith("▁") or not words:
                clean = tok.lstrip("▁")
                if not clean and words:
                    word_weights[-1] += vec
                else:
                    words.append(clean if clean else tok)
                    word_weights.append(vec.copy())
            else:
                words[-1] = words[-1] + tok
                word_weights[-1] += vec
    else:
        # WordPiece ('##')
        for idx, tok in enumerate(tokens):
            if tok in special:
                continue
            vec = attention_matrix[:, idx].astype(np.float64)
            if tok.startswith("##") and words:
                words[-1] = words[-1] + tok[2:]
                word_weights[-1] += vec
            else:
                words.append(tok)
                word_weights.append(vec.copy())

    if not words:
        return [], np.zeros((num_aspects, 0), dtype=np.float32)

    mat = np.stack(word_weights, axis=1)  # [A, W]
    row_sums = mat.sum(axis=1, keepdims=True)
    # Handle any zero-sum row safely with uniform weights
    zero_mask = row_sums.squeeze(-1) <= 1e-12
    safe_sums = np.where(row_sums > 1e-12, row_sums, 1.0)
    mat = mat / safe_sums
    if np.any(zero_mask):
        mat[zero_mask, :] = 1.0 / mat.shape[1]

    return words, mat.astype(np.float32)


class LastKLayerWeightedPooling(nn.Module):
    """Learnable softmax-weighted combination of the last K Transformer hidden layers."""

    def __init__(self, num_layers: int = 4) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))

    def forward(self, hidden_states: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Combine last-K hidden states `[B, T, D]` into a single fused tensor `[B, T, D]`."""
        k = min(self.num_layers, len(hidden_states))
        selected = torch.stack(hidden_states[-k:], dim=0)  # [K, B, T, D]
        weights = F.softmax(self.layer_weights[:k].float(), dim=0).to(selected.dtype)
        fused = torch.sum(selected * weights.view(k, 1, 1, 1), dim=0)
        return fused


class AspectAttentionPooling(nn.Module):
    """Aspect-Specific Scaled Dot-Product Attention Pooling over Transformer states.

    Uses `num_aspects` learnable query vectors attending over token representations.
    Produces both:
    - Aspect-specific context vectors `context` of shape `[B, num_aspects, D]`
    - Normalized per-aspect token attention weights `attn_weights` of shape `[B, num_aspects, T]`
      strictly masked so pad positions are 0.0 and non-pad positions sum to 1.0.
    """

    def __init__(
        self,
        hidden_size: int,
        num_aspects: int = NUM_ASPECTS,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_aspects = num_aspects
        self.scale = 1.0 / math.sqrt(hidden_size)

        self.aspect_queries = nn.Parameter(torch.empty(num_aspects, hidden_size))
        nn.init.normal_(self.aspect_queries, mean=0.0, std=0.02)

        self.key_proj = nn.Linear(hidden_size, hidden_size)
        self.key_norm = nn.LayerNorm(hidden_size)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        sequence_output: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute aspect-specific pooled vectors and normalized attention weights.

        Args:
            sequence_output: `[B, T, D]`
            attention_mask: `[B, T]` with 1 for real tokens and 0 for pad tokens.

        Returns:
            context: `[B, A, D]`
            attn_weights: `[B, A, T]` float32-normalized attention weights (sum == 1.0 over non-pad).
        """
        keys = self.key_norm(torch.tanh(self.key_proj(sequence_output)))  # [B, T, D]

        # Disable AMP autocast for attention scoring & softmax so float32 never overflows fp16
        with torch.amp.autocast(device_type=sequence_output.device.type, enabled=False):
            scores = (
                torch.einsum("ad,btd->bat", self.aspect_queries.float(), keys.float())
                * self.scale
            )
            mask_bool = attention_mask.bool().unsqueeze(1)  # [B, 1, T]
            scores = scores.masked_fill(~mask_bool, -1e9)

            attn_weights = F.softmax(scores, dim=-1)  # [B, A, T] in float32
            # Guarantee exact 0.0 on padded positions and exact sum == 1.0 on non-pad tokens
            attn_weights = attn_weights * mask_bool.float()
            denom = attn_weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            attn_weights = attn_weights / denom

        dropped_weights = self.attn_dropout(attn_weights).to(sequence_output.dtype)
        context = torch.bmm(dropped_weights, sequence_output)  # [B, A, D]
        return context, attn_weights


class MultiSampleDropoutHead(nn.Module):
    """Per-aspect classification head using Multi-Sample Dropout (5 parallel masks)."""

    def __init__(
        self,
        hidden_size: int,
        num_aspects: int,
        num_classes: int,
        num_samples: int = 5,
        dropout_rate: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_aspects = num_aspects
        self.num_classes = num_classes
        self.dropouts = nn.ModuleList(
            [nn.Dropout(dropout_rate) for _ in range(num_samples)]
        )
        # Aspect-specific weight & bias: [A, D, C] and [A, C]
        self.weight = nn.Parameter(torch.empty(num_aspects, hidden_size, num_classes))
        self.bias = nn.Parameter(torch.zeros(num_aspects, num_classes))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, aspect_repr: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            aspect_repr: `[B, A, D]`

        Returns:
            logits: `[B, A, C]`
        """
        logits_sum = None
        for drop in self.dropouts:
            h = drop(aspect_repr)
            logits = torch.einsum("bad,adc->bac", h, self.weight) + self.bias.unsqueeze(0)
            logits_sum = logits if logits_sum is None else (logits_sum + logits)
        return logits_sum / float(len(self.dropouts))


def focal_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    gamma: float = 1.0,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Numerically stable Focal Cross-Entropy loss (gamma=0 reduces to standard CE)."""
    if logits.numel() == 0:
        return logits.sum() * 0.0
    logits_f = logits.float()
    weight_f = weight.float() if weight is not None else None
    ce = F.cross_entropy(
        logits_f,
        targets,
        weight=weight_f,
        reduction="none",
        label_smoothing=label_smoothing,
    )
    if gamma <= 0.0:
        return ce.mean()
    # Compute pt from unweighted log_softmax so focal factor is well-calibrated in [0, 1]
    log_probs = F.log_softmax(logits_f, dim=-1)
    pt = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1).exp()
    focal_factor = (1.0 - pt).clamp(min=0.0) ** gamma
    return (focal_factor * ce).mean()


class PhoBERTMultiTaskABSA(nn.Module):
    """Pre-trained Vietnamese Transformer for Multi-Task Aspect-Based Sentiment Analysis.

    Supports two architectural modes:
    - `mode="multitask"` (default, primary SOTA model):
      Last-4-layer weighted pooling + Aspect-Specific Attention Pooling + gated global
      CLS/Mean fusion + 3 multi-task heads (Aspect Detection, Polarity, Joint 4-Class
      with 5x Multi-Sample Dropout).
    - `mode="vanilla"` (ablation baseline):
      Last-layer CLS pooling + single linear Joint 4-Class head.
    """

    def __init__(
        self,
        backbone_name: str = "vinai/phobert-base-v2",
        num_aspects: int = NUM_ASPECTS,
        aspects: Optional[Sequence[str]] = None,
        mode: str = "multitask",
        num_pool_layers: int = 4,
        dropout: float = 0.2,
        msd_samples: int = 5,
        focal_gamma: float = 1.0,
        label_smoothing: float = 0.02,
        loss_ad_weight: float = 0.5,
        loss_pol_weight: float = 0.5,
        fusion_alpha: float = 0.5,
        max_length: int = 160,
        use_word_segment: Optional[bool] = None,
        pretrained: bool = True,
        backbone_config: Optional[Any] = None,
        thresholds: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        if mode not in ("multitask", "vanilla"):
            raise ValueError(f"Unsupported mode '{mode}'. Choose 'multitask' or 'vanilla'.")

        self.backbone_name = backbone_name
        self.aspects = list(aspects) if aspects is not None else list(ASPECTS[:num_aspects])
        self.num_aspects = len(self.aspects)
        self.mode = mode
        self.num_pool_layers = num_pool_layers
        self.dropout_rate = dropout
        self.msd_samples = msd_samples
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing
        self.loss_ad_weight = loss_ad_weight
        self.loss_pol_weight = loss_pol_weight
        self.fusion_alpha = float(fusion_alpha)
        self.max_length = int(max_length)
        self.use_word_segment = (
            is_phobert_backbone(backbone_name)
            if use_word_segment is None
            else bool(use_word_segment)
        )

        # Per-aspect mention thresholds tuned on Dev (default 0.5 for each aspect)
        if thresholds is not None:
            self.thresholds = [float(t) for t in thresholds]
        else:
            self.thresholds = [0.5] * self.num_aspects

        # Optional tokenizer attached for standalone explain()/predict() convenience
        self.tokenizer: Optional[Any] = None

        # Load backbone config & model
        if backbone_config is not None:
            self.backbone_config = backbone_config
            self.backbone_config.output_hidden_states = True
            self.backbone = AutoModel.from_config(self.backbone_config)
        elif pretrained:
            self.backbone_config = AutoConfig.from_pretrained(
                backbone_name, output_hidden_states=True
            )
            self.backbone = AutoModel.from_pretrained(
                backbone_name, config=self.backbone_config
            )
        else:
            self.backbone_config = AutoConfig.from_pretrained(
                backbone_name, output_hidden_states=True
            )
            self.backbone = AutoModel.from_config(self.backbone_config)

        hidden_size = int(self.backbone_config.hidden_size)
        self.hidden_size = hidden_size

        if self.mode == "multitask":
            self.layer_pool = LastKLayerWeightedPooling(num_layers=num_pool_layers)
            self.aspect_attention = AspectAttentionPooling(
                hidden_size=hidden_size,
                num_aspects=self.num_aspects,
                dropout=dropout * 0.5,
            )
            self.global_proj = nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            # Small learnable gate initialized around sigmoid(-1.5) ~= 0.18 so
            # aspect-specific attention remains sharp while retaining global context.
            self.global_gate = nn.Parameter(torch.full((self.num_aspects, 1), -1.5))
            self.aspect_norm = nn.LayerNorm(hidden_size)
            self.aspect_ffn = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.aspect_out_norm = nn.LayerNorm(hidden_size)

            # Head 1: Aspect Detection (10 binary logits)
            self.ad_head = MultiSampleDropoutHead(
                hidden_size=hidden_size,
                num_aspects=self.num_aspects,
                num_classes=1,
                num_samples=msd_samples,
                dropout_rate=dropout,
            )
            # Head 2: Polarity (10 x 3 logits: Negative=0, Neutral=1, Positive=2)
            self.pol_head = MultiSampleDropoutHead(
                hidden_size=hidden_size,
                num_aspects=self.num_aspects,
                num_classes=3,
                num_samples=msd_samples,
                dropout_rate=dropout,
            )
            # Head 3: Joint 4-Class (10 x 4 logits: None=0, Neg=1, Neu=2, Pos=3)
            self.joint_head = MultiSampleDropoutHead(
                hidden_size=hidden_size,
                num_aspects=self.num_aspects,
                num_classes=4,
                num_samples=msd_samples,
                dropout_rate=dropout,
            )
        else:
            # Vanilla CLS-only single-head ablation
            self.cls_dropout = nn.Dropout(dropout)
            self.vanilla_head = nn.Linear(hidden_size, self.num_aspects * 4)

    def set_tokenizer(self, tokenizer: Any) -> None:
        """Attach a HuggingFace tokenizer instance for explain()/predict()."""
        self.tokenizer = tokenizer

    def enable_gradient_checkpointing(self) -> None:
        """Enable gradient checkpointing on the Transformer backbone to cut VRAM usage."""
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            try:
                self.backbone.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                self.backbone.gradient_checkpointing_enable()

    def freeze_embeddings(self) -> None:
        """Freeze token/position embeddings (saves ~49M trainable params on PhoBERT)."""
        if hasattr(self.backbone, "embeddings"):
            for param in self.backbone.embeddings.parameters():
                param.requires_grad = False
        # Pooler dense head is unused by our pooling layers; freeze to avoid wasted optimizer state
        if hasattr(self.backbone, "pooler") and self.backbone.pooler is not None:
            for param in self.backbone.pooler.parameters():
                param.requires_grad = False

    def freeze_bottom_layers(self, num_unfrozen_top_layers: int) -> None:
        """Freeze encoder layers except the top `num_unfrozen_top_layers` layers."""
        if num_unfrozen_top_layers < 0:
            return
        encoder = getattr(self.backbone, "encoder", None)
        layers = getattr(encoder, "layer", None) if encoder is not None else None
        if layers is None:
            return
        total = len(layers)
        freeze_until = max(0, total - num_unfrozen_top_layers)
        for idx in range(freeze_until):
            for param in layers[idx].parameters():
                param.requires_grad = False

    def cast_frozen_to_dtype(self, dtype: torch.dtype) -> int:
        """Cast fully-frozen backbone submodules (embeddings, frozen layers, pooler) to low precision.

        Cuts static VRAM by ~300-350 MB on 2 GB GPUs while keeping all trainable weights in FP32.
        """
        cast_params = 0

        def _maybe_cast(mod: Optional[nn.Module]) -> None:
            nonlocal cast_params
            if mod is None:
                return
            params = list(mod.parameters())
            if params and all(not p.requires_grad for p in params):
                mod.to(dtype=dtype)
                cast_params += sum(p.numel() for p in params)

        _maybe_cast(getattr(self.backbone, "embeddings", None))
        _maybe_cast(getattr(self.backbone, "pooler", None))
        encoder = getattr(self.backbone, "encoder", None)
        layers = getattr(encoder, "layer", None) if encoder is not None else None
        if layers is not None:
            for layer in layers:
                _maybe_cast(layer)
        return cast_params

    def get_parameter_groups(
        self,
        lr_backbone: float = 2e-5,
        lr_head: float = 2e-4,
        weight_decay: float = 0.01,
    ) -> List[Dict[str, Any]]:
        """Build differential learning rate parameter groups (backbone vs task heads)."""
        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm", "norm")
        backbone_decay, backbone_nodecay = [], []
        head_decay, head_nodecay = [], []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_backbone = name.startswith("backbone.")
            is_no_decay = any(nd in name for nd in no_decay)
            if is_backbone:
                (backbone_nodecay if is_no_decay else backbone_decay).append(param)
            else:
                (head_nodecay if is_no_decay else head_decay).append(param)

        groups: List[Dict[str, Any]] = []
        if backbone_decay:
            groups.append({"params": backbone_decay, "lr": lr_backbone, "weight_decay": weight_decay})
        if backbone_nodecay:
            groups.append({"params": backbone_nodecay, "lr": lr_backbone, "weight_decay": 0.0})
        if head_decay:
            groups.append({"params": head_decay, "lr": lr_head, "weight_decay": weight_decay})
        if head_nodecay:
            groups.append({"params": head_nodecay, "lr": lr_head, "weight_decay": 0.0})
        return groups

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        ad_pos_weight: Optional[torch.Tensor] = None,
        pol_class_weight: Optional[torch.Tensor] = None,
        joint_class_weight: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass returning logits, calibrated probabilities, attention, and optional loss.

        Args:
            input_ids: `[B, T]`
            attention_mask: `[B, T]`
            labels: Optional `[B, 10]` integer tensor in `{0, 1, 2, 3}`.
            ad_pos_weight: Optional `[10]` positive class weights for Aspect Detection BCE.
            pol_class_weight: Optional `[3]` class weights for Polarity loss.
            joint_class_weight: Optional `[4]` class weights for Joint 4-Class loss.

        Returns:
            Dict containing:
              - `joint_logits`: `[B, 10, 4]`
              - `ad_logits`: `[B, 10]` (multitask mode)
              - `pol_logits`: `[B, 10, 3]` (multitask mode)
              - `probs`: unified calibrated probabilities `[B, 10, 4]` (float32, sums to 1.0)
              - `attention_weights`: `[B, 10, T]` (float32, sums to 1.0 over non-pad tokens)
              - `loss`, `loss_joint`, `loss_ad`, `loss_pol` (when `labels` is provided)
        """
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=(self.mode != "vanilla"),
            return_dict=True,
        )

        if self.mode == "vanilla":
            cls_hidden = outputs.last_hidden_state[:, 0, :]  # [B, D]
            joint_logits = self.vanilla_head(self.cls_dropout(cls_hidden)).view(
                -1, self.num_aspects, 4
            )
            probs = F.softmax(joint_logits.float(), dim=-1)

            # Uniform attention over non-pad tokens as baseline placeholder
            mask_f = attention_mask.float()
            uniform = mask_f / mask_f.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            attn_weights = uniform.unsqueeze(1).expand(-1, self.num_aspects, -1)

            result: Dict[str, torch.Tensor] = {
                "joint_logits": joint_logits,
                "probs": probs,
                "attention_weights": attn_weights,
            }
            if labels is not None:
                loss_joint = focal_cross_entropy(
                    joint_logits.reshape(-1, 4),
                    labels.reshape(-1).long(),
                    weight=joint_class_weight,
                    gamma=0.0,
                    label_smoothing=0.0,
                )
                result["loss"] = loss_joint
                result["loss_joint"] = loss_joint
                result["loss_ad"] = torch.zeros_like(loss_joint)
                result["loss_pol"] = torch.zeros_like(loss_joint)
            return result

        # --- Multi-Task Architecture ---
        hidden_states = outputs.hidden_states
        seq_output = self.layer_pool(hidden_states)  # [B, T, D]

        # Global CLS + Attention-Masked Mean Pooling
        h_cls = seq_output[:, 0, :]  # [B, D]
        mask_expanded = attention_mask.unsqueeze(-1).to(seq_output.dtype)  # [B, T, 1]
        h_mean = (seq_output * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-6)
        h_global = self.global_proj(torch.cat([h_cls, h_mean], dim=-1))  # [B, D]

        # Aspect-Specific Attention Pooling
        aspect_ctx, attn_weights = self.aspect_attention(seq_output, attention_mask)  # [B, A, D], [B, A, T]

        # Gated fusion preserving sharp aspect specialization
        gate = torch.sigmoid(self.global_gate).unsqueeze(0).to(aspect_ctx.dtype)  # [1, A, 1]
        aspect_repr = self.aspect_norm(aspect_ctx + gate * h_global.unsqueeze(1))
        aspect_repr = self.aspect_out_norm(aspect_repr + self.aspect_ffn(aspect_repr))

        # Three Multi-Task Heads
        ad_logits = self.ad_head(aspect_repr).squeeze(-1)  # [B, A]
        pol_logits = self.pol_head(aspect_repr)  # [B, A, 3]
        joint_logits = self.joint_head(aspect_repr)  # [B, A, 4]

        # Unified calibrated 4-class probabilities `[B, A, 4]`
        probs = self.compute_unified_probs(
            joint_logits=joint_logits,
            ad_logits=ad_logits,
            pol_logits=pol_logits,
            fusion_alpha=self.fusion_alpha,
        )

        result = {
            "joint_logits": joint_logits,
            "ad_logits": ad_logits,
            "pol_logits": pol_logits,
            "probs": probs,
            "attention_weights": attn_weights,
        }

        if labels is not None:
            labels_long = labels.long()

            # 1. Joint 4-Class Focal/CE Loss
            loss_joint = focal_cross_entropy(
                joint_logits.reshape(-1, 4),
                labels_long.reshape(-1),
                weight=joint_class_weight,
                gamma=self.focal_gamma,
                label_smoothing=self.label_smoothing,
            )

            # 2. Aspect Detection Binary Cross-Entropy Loss
            ad_targets = (labels_long > 0).float()
            pos_w = ad_pos_weight.float() if ad_pos_weight is not None else None
            loss_ad = F.binary_cross_entropy_with_logits(
                ad_logits.float(),
                ad_targets,
                pos_weight=pos_w,
            )

            # 3. Sentiment Polarity Masked Loss (active aspects only: labels in {1, 2, 3} -> {0, 1, 2})
            active_mask = labels_long > 0
            if active_mask.any():
                active_logits = pol_logits[active_mask]  # [N_active, 3]
                active_targets = labels_long[active_mask] - 1  # in {0, 1, 2}
                loss_pol = focal_cross_entropy(
                    active_logits,
                    active_targets,
                    weight=pol_class_weight,
                    gamma=self.focal_gamma,
                    label_smoothing=self.label_smoothing,
                )
            else:
                loss_pol = torch.zeros_like(loss_joint)

            total_loss = (
                loss_joint
                + self.loss_ad_weight * loss_ad
                + self.loss_pol_weight * loss_pol
            )
            result["loss"] = total_loss
            result["loss_joint"] = loss_joint
            result["loss_ad"] = loss_ad
            result["loss_pol"] = loss_pol

        return result

    @staticmethod
    def compute_unified_probs(
        joint_logits: torch.Tensor,
        ad_logits: Optional[torch.Tensor] = None,
        pol_logits: Optional[torch.Tensor] = None,
        fusion_alpha: float = 0.5,
    ) -> torch.Tensor:
        """Combine Joint 4-class head and Dual (AD + Polarity) heads into calibrated `[B, A, 4]` probs."""
        p_joint = F.softmax(joint_logits.float(), dim=-1)
        if ad_logits is None or pol_logits is None or fusion_alpha >= 1.0:
            return p_joint
        p_active = torch.sigmoid(ad_logits.float()).unsqueeze(-1)  # [B, A, 1]
        p_pol = F.softmax(pol_logits.float(), dim=-1)  # [B, A, 3]
        p_dual = torch.cat([1.0 - p_active, p_active * p_pol], dim=-1)  # [B, A, 4]
        probs = fusion_alpha * p_joint + (1.0 - fusion_alpha) * p_dual
        # Guarantee exact simplex normalization
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return probs

    @staticmethod
    def decode_probs(
        probs: np.ndarray,
        thresholds: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Decode `[N, A, 4]` or `[A, 4]` probabilities using per-aspect mention thresholds.

        An aspect `a` is predicted as active iff `(1 - probs[..., a, 0]) >= thresholds[a]`,
        in which case its polarity is `1 + argmax(probs[..., a, 1:4])`.
        """
        arr = np.asarray(probs, dtype=np.float32)
        squeeze = arr.ndim == 2
        if squeeze:
            arr = arr[None, ...]
        num_aspects = arr.shape[1]
        if thresholds is None:
            thr = np.full((num_aspects,), 0.5, dtype=np.float32)
        else:
            thr = np.asarray(thresholds, dtype=np.float32).reshape(num_aspects)

        mention_prob = 1.0 - arr[:, :, 0]  # [N, A]
        active = mention_prob >= thr[None, :]
        pol_pred = 1 + np.argmax(arr[:, :, 1:4], axis=-1)  # [N, A] in {1, 2, 3}
        preds = np.where(active, pol_pred, 0).astype(np.int64)
        return preds[0] if squeeze else preds

    def _prepare_text(
        self,
        text: str,
        preprocess_fn: Optional[Any] = None,
    ) -> str:
        """Apply optional preprocessor callable/object selecting segmented vs normalized text."""
        if preprocess_fn is None:
            return text
        if callable(preprocess_fn):
            out = preprocess_fn(text)
        elif hasattr(preprocess_fn, "preprocess"):
            out = preprocess_fn.preprocess(text)
        else:
            return text

        if isinstance(out, dict):
            if self.use_word_segment:
                return str(out.get("text_segmented") or out.get("text_norm") or text)
            return str(out.get("text_norm") or out.get("text_segmented") or text)
        return str(out)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @torch.no_grad()
    def predict(
        self,
        texts: Sequence[str],
        preprocess_fn: Optional[Any] = None,
        batch_size: int = 16,
        tokenizer: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Batch inference returning predictions `[N, 10]` and calibrated probs `[N, 10, 4]`."""
        tok = tokenizer or self.tokenizer
        if tok is None:
            tok = AutoTokenizer.from_pretrained(self.backbone_name)
            self.tokenizer = tok

        self.eval()
        dev = self.device
        prepared = [self._prepare_text(t, preprocess_fn) for t in texts]

        all_probs: List[np.ndarray] = []
        t0 = time.perf_counter()
        for start in range(0, len(prepared), batch_size):
            batch_texts = prepared[start : start + batch_size]
            enc = tok(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(dev)
            attention_mask = enc["attention_mask"].to(dev)
            out = self.forward(input_ids=input_ids, attention_mask=attention_mask)
            all_probs.append(out["probs"].detach().cpu().numpy())

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        probs = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, self.num_aspects, 4), dtype=np.float32)
        preds = self.decode_probs(probs, self.thresholds)
        ms_per_sample = elapsed_ms / max(1, len(texts))
        return {
            "y_pred": preds,
            "y_prob": probs,
            "inference_time_ms_per_sample": float(ms_per_sample),
        }

    @torch.no_grad()
    def explain(
        self,
        text: str,
        preprocess_fn: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Run single-review inference with per-aspect word-level attention interpretability.

        Args:
            text: Raw Vietnamese review text (or pre-segmented if `preprocess_fn` is None).
            preprocess_fn: Optional callable or `VietnamesePreprocessor` instance.
            tokenizer: Optional tokenizer override (defaults to `self.tokenizer`).

        Returns:
            Dictionary with keys:
              - `text`: raw input text
              - `input_text`: preprocessed text fed into tokenizer
              - `tokens`: list of merged word-level tokens (special tokens excluded)
              - `attention_weights`: `{aspect: [float, ...]}` aligned with `tokens` (sums to 1.0)
              - `raw_tokens`: list of non-pad subword tokens (including `<s>`, `</s>`)
              - `raw_attention`: `{aspect: [float, ...]}` aligned with `raw_tokens` (sums to 1.0)
              - `token_weights`: `{aspect: [{"token": str, "weight": float}, ...]}`
              - `predictions`: `{aspect: {"label_id", "label", "confidence", "mention_prob", "probs", "prob_vector"}}`
              - `detected_aspects`: list of active `{aspect, polarity, label_id, confidence}` dicts
              - `label_vector`: `[10 ints in 0..3]`
              - `latency_ms`: float
        """
        tok = tokenizer or self.tokenizer
        if tok is None:
            tok = AutoTokenizer.from_pretrained(self.backbone_name)
            self.tokenizer = tok

        self.eval()
        dev = self.device
        t0 = time.perf_counter()
        input_text = self._prepare_text(text, preprocess_fn)

        enc = tok(
            input_text,
            padding=False,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(dev)
        attention_mask = enc["attention_mask"].to(dev)

        out = self.forward(input_ids=input_ids, attention_mask=attention_mask)
        probs = out["probs"][0].detach().cpu().numpy()  # [A, 4]
        attn = out["attention_weights"][0].detach().cpu().numpy()  # [A, T]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        valid_len = int(attention_mask[0].sum().item())
        valid_ids = input_ids[0, :valid_len].detach().cpu().tolist()
        raw_tokens = tok.convert_ids_to_tokens(valid_ids)
        raw_attn_mat = attn[:, :valid_len]  # [A, valid_len], each row sums to 1.0

        words, word_attn_mat = merge_subword_attention(raw_tokens, raw_attn_mat)
        pred_vec = self.decode_probs(probs, self.thresholds).tolist()

        predictions: Dict[str, Dict[str, Any]] = {}
        detected_aspects: List[Dict[str, Any]] = []
        attention_weights_dict: Dict[str, List[float]] = {}
        raw_attention_dict: Dict[str, List[float]] = {}
        token_weights_dict: Dict[str, List[Dict[str, Any]]] = {}

        for a_idx, aspect in enumerate(self.aspects):
            label_id = int(pred_vec[a_idx])
            label_name = ID_TO_LABEL[label_id]
            p_vec = [float(x) for x in probs[a_idx].tolist()]
            mention_prob = float(1.0 - p_vec[0])
            confidence = float(p_vec[label_id])

            predictions[aspect] = {
                "label_id": label_id,
                "label": label_name,
                "confidence": confidence,
                "mention_prob": mention_prob,
                "probs": {
                    ID_TO_LABEL[c]: float(p_vec[c]) for c in range(4)
                },
                "prob_vector": p_vec,
            }
            if label_id > 0:
                detected_aspects.append(
                    {
                        "aspect": aspect,
                        "polarity": label_name,
                        "label_id": label_id,
                        "confidence": confidence,
                        "mention_prob": mention_prob,
                    }
                )

            w_list = [float(x) for x in word_attn_mat[a_idx].tolist()] if len(words) > 0 else []
            r_list = [float(x) for x in raw_attn_mat[a_idx].tolist()]
            attention_weights_dict[aspect] = w_list
            raw_attention_dict[aspect] = r_list
            token_weights_dict[aspect] = [
                {"token": w, "weight": float(wt)} for w, wt in zip(words, w_list)
            ]

        return {
            "text": text,
            "input_text": input_text,
            "tokens": words,
            "attention_weights": attention_weights_dict,
            "raw_tokens": raw_tokens,
            "raw_attention": raw_attention_dict,
            "token_weights": token_weights_dict,
            "predictions": predictions,
            "detected_aspects": detected_aspects,
            "label_vector": pred_vec,
            "latency_ms": float(latency_ms),
        }

    def save_checkpoint(
        self,
        checkpoint_dir: Union[str, Path],
        tokenizer: Optional[Any] = None,
        thresholds: Optional[Sequence[float]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save model architecture config, backbone config, weights, and tokenizer."""
        ckpt_path = Path(checkpoint_dir)
        ckpt_path.mkdir(parents=True, exist_ok=True)

        if thresholds is not None:
            self.thresholds = [float(t) for t in thresholds]

        config_payload: Dict[str, Any] = {
            "model_class": "PhoBERTMultiTaskABSA",
            "backbone_name": self.backbone_name,
            "aspects": self.aspects,
            "num_aspects": self.num_aspects,
            "mode": self.mode,
            "num_pool_layers": self.num_pool_layers,
            "dropout": self.dropout_rate,
            "msd_samples": self.msd_samples,
            "focal_gamma": self.focal_gamma,
            "label_smoothing": self.label_smoothing,
            "loss_ad_weight": self.loss_ad_weight,
            "loss_pol_weight": self.loss_pol_weight,
            "fusion_alpha": self.fusion_alpha,
            "max_length": self.max_length,
            "use_word_segment": self.use_word_segment,
            "thresholds": self.thresholds,
            "label_to_id": LABEL_TO_ID,
            "id_to_label": {str(k): v for k, v in ID_TO_LABEL.items()},
        }
        if extra_metadata:
            config_payload["metadata"] = extra_metadata

        with open(ckpt_path / "absa_config.json", "w", encoding="utf-8") as f:
            json.dump(config_payload, f, ensure_ascii=False, indent=2)

        # Save HuggingFace backbone config for fully offline instantiation
        backbone_cfg_dir = ckpt_path / "backbone_config"
        backbone_cfg_dir.mkdir(parents=True, exist_ok=True)
        self.backbone_config.save_pretrained(str(backbone_cfg_dir))

        # Save weights on CPU in pure FP32 so checkpoint loads seamlessly on CPU or CUDA
        cpu_state = {
            k: (v.detach().cpu().float() if v.is_floating_point() else v.detach().cpu())
            for k, v in self.state_dict().items()
        }
        torch.save(cpu_state, ckpt_path / "model_weights.pt")

        tok = tokenizer or self.tokenizer
        if tok is not None:
            tok_dir = ckpt_path / "tokenizer"
            tok_dir.mkdir(parents=True, exist_ok=True)
            tok.save_pretrained(str(tok_dir))

        return ckpt_path

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_dir: Union[str, Path],
        device: Union[str, torch.device] = "cpu",
    ) -> "PhoBERTMultiTaskABSA":
        """Load a saved `PhoBERTMultiTaskABSA` checkpoint (fully offline if tokenizer saved)."""
        ckpt_path = Path(checkpoint_dir)
        cfg_file = ckpt_path / "absa_config.json"
        weights_file = ckpt_path / "model_weights.pt"
        if not cfg_file.exists():
            raise FileNotFoundError(f"Missing checkpoint config: {cfg_file}")
        if not weights_file.exists():
            raise FileNotFoundError(f"Missing checkpoint weights: {weights_file}")

        with open(cfg_file, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        backbone_cfg_dir = ckpt_path / "backbone_config"
        if backbone_cfg_dir.exists():
            backbone_config = AutoConfig.from_pretrained(str(backbone_cfg_dir))
        else:
            backbone_config = AutoConfig.from_pretrained(cfg["backbone_name"])

        model = cls(
            backbone_name=cfg["backbone_name"],
            num_aspects=cfg.get("num_aspects", len(cfg.get("aspects", ASPECTS))),
            aspects=cfg.get("aspects", ASPECTS),
            mode=cfg.get("mode", "multitask"),
            num_pool_layers=cfg.get("num_pool_layers", 4),
            dropout=cfg.get("dropout", 0.2),
            msd_samples=cfg.get("msd_samples", 5),
            focal_gamma=cfg.get("focal_gamma", 1.0),
            label_smoothing=cfg.get("label_smoothing", 0.02),
            loss_ad_weight=cfg.get("loss_ad_weight", 0.5),
            loss_pol_weight=cfg.get("loss_pol_weight", 0.5),
            fusion_alpha=cfg.get("fusion_alpha", 0.5),
            max_length=cfg.get("max_length", 160),
            use_word_segment=cfg.get("use_word_segment", None),
            pretrained=False,
            backbone_config=backbone_config,
            thresholds=cfg.get("thresholds", None),
        )

        target_device = torch.device(device)
        state_dict = torch.load(weights_file, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        model.to(target_device)
        model.eval()

        tok_dir = ckpt_path / "tokenizer"
        if tok_dir.exists():
            model.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
        else:
            model.tokenizer = AutoTokenizer.from_pretrained(cfg["backbone_name"])

        return model


def load_checkpoint(
    checkpoint_dir: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> PhoBERTMultiTaskABSA:
    """Module-level convenience loader compatible with UnifiedABSAPredictor."""
    return PhoBERTMultiTaskABSA.load_checkpoint(checkpoint_dir=checkpoint_dir, device=device)

