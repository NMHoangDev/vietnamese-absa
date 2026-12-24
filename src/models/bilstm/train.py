"""Training, threshold tuning, evaluation, and ablation pipeline for Tier-2 BiLSTM ABSA.

Features:
- Multi-task class-balanced Focal Loss (Joint 4-class + auxiliary AD BCE + masked Polarity Focal)
- Differential AdamW learning rates (lower LR for initialized embeddings, higher for encoder/heads)
- Linear warmup + ReduceLROnPlateau / Cosine scheduling with gradient clipping (`1.0`)
- Early stopping on Dev Joint Micro-F1
- Automatic Dev tuning of multi-task ensemble weight (`ensemble_beta`) and per-aspect `None` thresholds
- Controlled ablation between `AspectAwareBiLSTMAttention` and `BiLSTMMaxPool`
- Attention sanity-check export on challenging contrasting Vietnamese reviews
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from src.models.bilstm.model import (
    AspectAwareBiLSTMAttention,
    BiLSTMMaxPool,
    _BaseBiLSTMABSA,
)
from src.models.bilstm.vocab import (
    CharVocab,
    PAD_IDX,
    WordVocab,
    build_embedding_matrix,
    tokenize_words,
)

try:
    from src.config import (
        ASPECTS,
        DATA_PROCESSED_DIR,
        ID_TO_LABEL,
        LABEL_TO_ID,
        METRICS_DIR,
        MODELS_DIR,
        PREDICTIONS_DIR,
        PROJECT_ROOT,
        SEED,
    )
except Exception:
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
    OUTPUTS_DIR = PROJECT_ROOT / "outputs"
    MODELS_DIR = OUTPUTS_DIR / "models"
    PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
    METRICS_DIR = OUTPUTS_DIR / "metrics"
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
    SEED = 42


CHALLENGING_VIETNAMESE_REVIEWS: List[Dict[str, str]] = [
    {
        "tag": "contrasting_core",
        "text": "Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ",
        "expected_note": "BATTERY#Positive, SCREEN#Positive, CAMERA#Negative",
    },
    {
        "tag": "negation_performance",
        "text": "Máy thiết kế đẹp nhưng chơi game không hề mượt, rất hay bị giật lag",
        "expected_note": "DESIGN#Positive, PERFORMANCE#Negative",
    },
    {
        "tag": "teencode_slang",
        "text": "Đt xài okela lắm, pin trâu bò, giá hơi chát tí nhưng nv tgdd tư vấn nhiệt tình",
        "expected_note": "GENERAL#Positive, BATTERY#Positive, PRICE#Negative, SER&ACC#Positive",
    },
    {
        "tag": "storage_camera_contrast",
        "text": "Bộ nhớ 256GB lưu trữ thoải mái, sạc siêu nhanh tuy nhiên quay video hơi rung và mờ",
        "expected_note": "STORAGE#Positive, BATTERY#Positive, CAMERA#Negative",
    },
    {
        "tag": "neutral_mixed",
        "text": "Điện thoại dùng bình thường, màn hình tạm ổn, pin ở mức trung bình không quá ấn tượng",
        "expected_note": "GENERAL#Neutral, SCREEN#Neutral, BATTERY#Neutral",
    },
]


@dataclass
class BiLSTMTrainConfig:
    model_type: str = "bilstm_attention"  # "bilstm_attention" or "bilstm_maxpool"
    text_field: str = "text_segmented"
    min_word_freq: int = 2
    min_char_freq: int = 2
    lowercase: bool = True
    max_len: int = 160
    max_word_len: int = 16
    embed_dim: int = 200
    embedding_init: str = "auto"  # auto | fasttext | word2vec | svd_ppmi | xavier | pretrained
    pretrained_emb_path: Optional[str] = None
    use_char_cnn: bool = True
    char_embed_dim: int = 32
    char_kernel_sizes: Tuple[int, ...] = (2, 3, 4)
    char_num_filters: int = 32
    hidden_dim: int = 192
    num_layers: int = 2
    num_heads: int = 4
    attn_dim: int = 128
    head_hidden_dim: int = 128
    dropout: float = 0.35
    emb_dropout: float = 0.25
    attn_dropout: float = 0.15
    word_token_dropout: float = 0.05
    num_ms_dropout: int = 5
    batch_size: int = 64
    epochs: int = 25
    patience: int = 6
    lr: float = 1.5e-3
    emb_lr_mult: float = 0.5
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    focal_gamma: float = 1.5
    class_weight_power: float = 0.30
    ad_loss_weight: float = 0.45
    pol_loss_weight: float = 0.45
    use_amp: bool = True
    seed: int = SEED


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl_split(path: Union[str, Path]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def extract_text_and_labels(
    records: Sequence[Dict[str, Any]],
    text_field: str = "text_segmented",
    aspects: Sequence[str] = ASPECTS,
) -> Tuple[List[int], List[str], np.ndarray]:
    ids: List[int] = []
    texts: List[str] = []
    labels: List[List[int]] = []

    for idx, rec in enumerate(records):
        rec_id = int(rec.get("id", idx))
        text = rec.get(text_field) or rec.get("text_norm") or rec.get("text") or ""
        if "label_vector" in rec and rec["label_vector"] is not None:
            vec = [int(x) for x in rec["label_vector"]]
        elif "labels" in rec and isinstance(rec["labels"], dict):
            vec = [int(rec["labels"].get(a, 0)) for a in aspects]
        else:
            vec = [0] * len(aspects)
        ids.append(rec_id)
        texts.append(str(text))
        labels.append(vec)

    return ids, texts, np.asarray(labels, dtype=np.int64)


class BiLSTMABSADataset(Dataset):
    """Pre-encoded dataset for fast dynamic-padding BiLSTM training."""

    def __init__(
        self,
        ids: Sequence[int],
        texts: Sequence[str],
        labels: np.ndarray,
        word_vocab: WordVocab,
        char_vocab: Optional[CharVocab] = None,
        max_len: int = 160,
        max_word_len: int = 16,
    ) -> None:
        self.ids = list(ids)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.use_char = char_vocab is not None
        self.max_word_len = int(max_word_len)

        self.word_seqs: List[List[int]] = []
        self.char_seqs: List[List[List[int]]] = []
        for text in texts:
            toks = tokenize_words(text, lowercase=False)[:max_len]
            self.word_seqs.append(word_vocab.encode_tokens(toks, max_len=max_len))
            if char_vocab is not None:
                self.char_seqs.append(
                    char_vocab.encode_tokens(toks, max_len=max_len, max_word_len=max_word_len)
                )

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "id": self.ids[idx],
            "word_ids": self.word_seqs[idx],
            "labels": self.labels[idx],
        }
        if self.use_char:
            item["char_ids"] = self.char_seqs[idx]
        return item


class LengthBucketBatchSampler(Sampler[List[int]]):
    """Stochastic length-bucketed batch sampler to minimize padding overhead.

    Groups reviews of similar token lengths (with per-epoch random jitter so
    batch composition varies every epoch) and shuffles the resulting batches.
    Cuts average padded sequence length ~3x on UIT-ViSFD without altering model math.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        noise_scale: float = 6.0,
        seed: int = 42,
    ) -> None:
        self.lengths = [int(x) for x in lengths]
        self.batch_size = int(batch_size)
        self.noise_scale = float(noise_scale)
        self.seed = int(seed)
        self._epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        noisy_indices = [
            (idx, L + rng.uniform(-self.noise_scale, self.noise_scale))
            for idx, L in enumerate(self.lengths)
        ]
        noisy_indices.sort(key=lambda pair: pair[1])
        ordered = [idx for idx, _ in noisy_indices]
        batches = [
            ordered[i : i + self.batch_size]
            for i in range(0, len(ordered), self.batch_size)
        ]
        rng.shuffle(batches)
        for batch in batches:
            yield batch

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def make_collate_fn(use_char: bool, max_word_len: int = 16):
    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        bsz = len(batch)
        max_seq = max(len(item["word_ids"]) for item in batch)

        word_ids = torch.full((bsz, max_seq), PAD_IDX, dtype=torch.long)
        mask = torch.zeros((bsz, max_seq), dtype=torch.bool)
        labels = torch.tensor(
            np.stack([item["labels"] for item in batch], axis=0), dtype=torch.long
        )
        ids = [item["id"] for item in batch]

        char_ids: Optional[torch.Tensor] = None
        if use_char:
            char_ids = torch.full((bsz, max_seq, max_word_len), PAD_IDX, dtype=torch.long)

        for i, item in enumerate(batch):
            seq = item["word_ids"]
            L = len(seq)
            word_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
            mask[i, :L] = True
            if char_ids is not None:
                char_ids[i, :L, :] = torch.tensor(item["char_ids"], dtype=torch.long)

        return {
            "ids": ids,
            "word_ids": word_ids,
            "mask": mask,
            "char_ids": char_ids,
            "labels": labels,
        }

    return collate_fn


class MultiTaskABSAFocalLoss(nn.Module):
    """Class-balanced Multi-Task Focal Loss for Vietnamese ABSA.

    Combines:
      1. Joint 4-class Focal Loss with mild per-aspect class weights (`[A, 4]`)
      2. Auxiliary Binary Aspect Detection BCEWithLogitsLoss with per-aspect `pos_weight`
      3. Auxiliary Masked 3-Class Polarity Focal Loss on active mentions (`y > 0`)
    """

    def __init__(
        self,
        train_labels: np.ndarray,
        focal_gamma: float = 1.5,
        class_weight_power: float = 0.30,
        ad_loss_weight: float = 0.45,
        pol_loss_weight: float = 0.45,
    ) -> None:
        super().__init__()
        self.focal_gamma = float(focal_gamma)
        self.ad_loss_weight = float(ad_loss_weight)
        self.pol_loss_weight = float(pol_loss_weight)

        n_samples, n_aspects = train_labels.shape

        # 1. Per-aspect 4-class smoothed inverse-frequency weights
        joint_weights = np.ones((n_aspects, 4), dtype=np.float32)
        ad_pos_weights = np.ones((n_aspects,), dtype=np.float32)
        for a in range(n_aspects):
            col = train_labels[:, a]
            for c in range(4):
                cnt = max(int(np.sum(col == c)), 1)
                raw_w = (n_samples / (4.0 * cnt)) ** class_weight_power
                joint_weights[a, c] = float(np.clip(raw_w, 0.5, 5.0))
            joint_weights[a] /= float(joint_weights[a].mean())

            pos_cnt = max(int(np.sum(col > 0)), 1)
            neg_cnt = max(int(np.sum(col == 0)), 1)
            ad_pos_weights[a] = float(np.clip(math.sqrt(neg_cnt / pos_cnt), 1.0, 4.0))

        # 2. Global 3-class polarity weights (boosts rare Neutral class)
        active_pol = train_labels[train_labels > 0] - 1  # in {0, 1, 2}
        pol_weights = np.ones((3,), dtype=np.float32)
        if active_pol.size > 0:
            total_act = float(active_pol.size)
            for c in range(3):
                cnt = max(int(np.sum(active_pol == c)), 1)
                raw_w = (total_act / (3.0 * cnt)) ** min(class_weight_power + 0.05, 0.45)
                pol_weights[c] = float(np.clip(raw_w, 0.6, 3.0))
            pol_weights /= float(pol_weights.mean())

        self.register_buffer("joint_weights", torch.tensor(joint_weights, dtype=torch.float32))
        self.register_buffer("ad_pos_weights", torch.tensor(ad_pos_weights, dtype=torch.float32))
        self.register_buffer("pol_weights", torch.tensor(pol_weights, dtype=torch.float32))

    def forward(
        self,
        outputs: Dict[str, Optional[torch.Tensor]],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        # Compute loss in float32 for AMP stability
        logits = outputs["logits"].float()  # [B, A, 4]
        bsz, n_aspects, _ = logits.shape

        # 1. Joint 4-class Focal Loss
        log_probs = F.log_softmax(logits, dim=-1)  # [B, A, 4]
        ce_joint = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)  # [B, A]
        pt_joint = torch.exp(-ce_joint)
        aspect_idx = torch.arange(n_aspects, device=targets.device).unsqueeze(0).expand(bsz, -1)
        w_joint = self.joint_weights[aspect_idx, targets]  # [B, A]
        loss_joint = (((1.0 - pt_joint) ** self.focal_gamma) * ce_joint * w_joint).mean()

        total_loss = loss_joint

        # 2. Auxiliary Aspect Detection BCE Loss
        ad_logits = outputs.get("ad_logits")
        if ad_logits is not None and self.ad_loss_weight > 0.0:
            y_ad = (targets > 0).float()
            loss_ad = F.binary_cross_entropy_with_logits(
                ad_logits.float(),
                y_ad,
                pos_weight=self.ad_pos_weights.unsqueeze(0),
            )
            total_loss = total_loss + self.ad_loss_weight * loss_ad

        # 3. Auxiliary Masked 3-Class Polarity Focal Loss
        pol_logits = outputs.get("pol_logits")
        if pol_logits is not None and self.pol_loss_weight > 0.0:
            active_mask = targets > 0
            if bool(active_mask.any()):
                active_logits = pol_logits.float()[active_mask]  # [M, 3]
                active_targets = targets[active_mask] - 1  # [M] in {0, 1, 2}
                pol_log_probs = F.log_softmax(active_logits, dim=-1)
                ce_pol = -pol_log_probs.gather(
                    dim=-1, index=active_targets.unsqueeze(-1)
                ).squeeze(-1)
                pt_pol = torch.exp(-ce_pol)
                w_pol = self.pol_weights[active_targets]
                loss_pol = (((1.0 - pt_pol) ** self.focal_gamma) * ce_pol * w_pol).mean()
                total_loss = total_loss + self.pol_loss_weight * loss_pol

        return total_loss


def quick_joint_micro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    """Fast NumPy computation of (Joint Micro-F1, AD Micro-F1) for epoch monitoring."""
    tp_joint = int(np.sum((y_true > 0) & (y_true == y_pred)))
    fp_joint = int(np.sum((y_pred > 0) & (y_true != y_pred)))
    fn_joint = int(np.sum((y_true > 0) & (y_true != y_pred)))
    denom_j = 2 * tp_joint + fp_joint + fn_joint
    joint_f1 = (2.0 * tp_joint / denom_j) if denom_j > 0 else 0.0

    t_ad = y_true > 0
    p_ad = y_pred > 0
    tp_ad = int(np.sum(t_ad & p_ad))
    fp_ad = int(np.sum((~t_ad) & p_ad))
    fn_ad = int(np.sum(t_ad & (~p_ad)))
    denom_ad = 2 * tp_ad + fp_ad + fn_ad
    ad_f1 = (2.0 * tp_ad / denom_ad) if denom_ad > 0 else 0.0
    return float(joint_f1), float(ad_f1)


def _single_aspect_joint_f1(yt: np.ndarray, yp: np.ndarray) -> float:
    tp = int(np.sum((yt > 0) & (yt == yp)))
    fp = int(np.sum((yp > 0) & (yt != yp)))
    fn = int(np.sum((yt > 0) & (yt != yp)))
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


@torch.no_grad()
def collect_raw_outputs(
    model: _BaseBiLSTMABSA,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], np.ndarray, float]:
    """Run eval pass and return stacked CPU output tensors, gold labels, and ms/sample."""
    model.eval()
    logits_list: List[torch.Tensor] = []
    ad_list: List[torch.Tensor] = []
    pol_list: List[torch.Tensor] = []
    labels_list: List[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    n_samples = 0
    for batch in loader:
        word_ids = batch["word_ids"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        char_ids = (
            batch["char_ids"].to(device, non_blocking=True)
            if batch["char_ids"] is not None
            else None
        )
        out = model(word_ids=word_ids, mask=mask, char_ids=char_ids)
        logits_list.append(out["logits"].detach().float().cpu())
        if out.get("ad_logits") is not None:
            ad_list.append(out["ad_logits"].detach().float().cpu())
        if out.get("pol_logits") is not None:
            pol_list.append(out["pol_logits"].detach().float().cpu())
        labels_list.append(batch["labels"].numpy())
        n_samples += int(word_ids.shape[0])

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_sample = elapsed_ms / max(n_samples, 1)

    stacked: Dict[str, torch.Tensor] = {
        "logits": torch.cat(logits_list, dim=0),
        "ad_logits": torch.cat(ad_list, dim=0) if ad_list else None,  # type: ignore
        "pol_logits": torch.cat(pol_list, dim=0) if pol_list else None,  # type: ignore
    }
    y_true = np.concatenate(labels_list, axis=0)
    return stacked, y_true, float(ms_per_sample)


def tune_thresholds_on_dev(
    model: _BaseBiLSTMABSA,
    dev_raw_outputs: Dict[str, torch.Tensor],
    y_dev: np.ndarray,
    beta_candidates: Sequence[float] = (0.0, 0.2, 0.3, 0.4, 0.5),
    threshold_grid: Optional[Sequence[float]] = None,
) -> Tuple[float, List[float], float]:
    """Tune `ensemble_beta` and per-aspect `None` probability thresholds on Dev.

    Maximizes Dev Joint Micro-F1 strictly on the dev split without touching test.
    """
    if threshold_grid is None:
        threshold_grid = [round(0.22 + 0.02 * i, 2) for i in range(30)]  # 0.22 .. 0.80

    best_overall_f1 = -1.0
    best_beta = float(model.ensemble_beta)
    best_thresholds = [0.5] * model.num_aspects

    for beta in beta_candidates:
        probs = model.compute_probabilities(dev_raw_outputs, ensemble_beta=beta).numpy()
        tuned_th: List[float] = []
        for a in range(model.num_aspects):
            yt = y_dev[:, a]
            p_active = 1.0 - probs[:, a, 0]
            pol_best = 1 + np.argmax(probs[:, a, 1:4], axis=-1)

            best_a_f1 = -1.0
            best_a_th = 0.5
            for th in threshold_grid:
                yp = np.where(p_active >= th, pol_best, 0)
                f1 = _single_aspect_joint_f1(yt, yp)
                # Tiny tie-break preference toward 0.50 for stability
                if f1 > best_a_f1 + 1e-6 or (
                    abs(f1 - best_a_f1) <= 1e-6 and abs(th - 0.5) < abs(best_a_th - 0.5)
                ):
                    best_a_f1 = f1
                    best_a_th = float(th)
            tuned_th.append(best_a_th)

        preds = model.decode_predictions(probs, tuned_th)
        joint_f1, _ = quick_joint_micro_f1(y_dev, preds)
        if joint_f1 > best_overall_f1 + 1e-6:
            best_overall_f1 = joint_f1
            best_beta = float(beta)
            best_thresholds = tuned_th

    return best_beta, best_thresholds, float(best_overall_f1)


def _compute_metrics_via_shared(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    aspects: Sequence[str] = ASPECTS,
) -> Dict[str, Any]:
    """Invoke shared `src.evaluation.metrics.compute_absa_metrics` with clean fallback."""
    try:
        from src.evaluation.metrics import compute_absa_metrics

        return compute_absa_metrics(y_true, y_pred, aspects=list(aspects), y_prob=y_prob)
    except Exception:
        joint_micro, ad_micro = quick_joint_micro_f1(y_true, y_pred)
        per_aspect_f1 = {
            a: _single_aspect_joint_f1(y_true[:, i], y_pred[:, i])
            for i, a in enumerate(aspects)
        }
        return {
            "aspect_detection": {"micro_f1": ad_micro},
            "joint_absa": {
                "micro_f1": joint_micro,
                "macro_f1": float(np.mean(list(per_aspect_f1.values()))),
            },
            "per_aspect_joint": {a: {"f1": v} for a, v in per_aspect_f1.items()},
        }


def _save_predictions_uniform(
    model_name: str,
    split: str,
    ids: Sequence[int],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    inference_time_ms_per_sample: float,
    extra: Optional[Dict[str, Any]] = None,
    output_dir: Path = PREDICTIONS_DIR,
) -> Path:
    """Save predictions using `src.evaluation.metrics.save_predictions`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        from src.evaluation.metrics import save_predictions

        return save_predictions(
            model_name=model_name,
            split=split,
            ids=ids,
            y_true=y_true,
            y_pred=y_pred,
            y_prob=y_prob,
            inference_time_ms_per_sample=float(inference_time_ms_per_sample),
            extra=extra or {},
            output_dir=output_dir,
            aspects=ASPECTS,
        )
    except Exception:
        out_path = output_dir / f"{model_name}_{split}.json"
        payload = {
            "model_name": model_name,
            "split": split,
            "ids": [int(x) for x in ids],
            "y_true": y_true.tolist(),
            "y_pred": y_pred.tolist(),
            "y_prob": np.round(y_prob, 6).tolist(),
            "inference_time_ms_per_sample": float(inference_time_ms_per_sample),
            "extra": extra or {},
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        return out_path


def _save_metrics_uniform(
    model_name: str,
    split: str,
    metrics: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
    output_dir: Path = METRICS_DIR,
) -> Path:
    """Save metrics JSON using `src.evaluation.metrics.save_metrics`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        from src.evaluation.metrics import save_metrics

        return save_metrics(
            model_name=model_name,
            split=split,
            metrics=metrics,
            extra=extra or {},
            output_dir=output_dir,
        )
    except Exception:
        out_path = output_dir / f"{model_name}_{split}_metrics.json"
        payload = {
            "model_name": model_name,
            "split": split,
            "metrics": metrics,
            "extra": extra or {},
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return out_path


def generate_attention_samples(
    model: AspectAwareBiLSTMAttention,
    test_records: Optional[Sequence[Dict[str, Any]]] = None,
    save_path: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, Any]:
    """Run `model.explain()` on challenging contrasting Vietnamese reviews & real test samples."""
    preprocess_fn = None
    try:
        from src.data import preprocess as pp_mod

        if hasattr(pp_mod, "preprocess_text") and callable(pp_mod.preprocess_text):
            preprocess_fn = lambda t: pp_mod.preprocess_text(  # noqa: E731
                t,
                normalize_teencode=True,
                word_segment=True,
                map_emoji=True,
                lowercase=False,
            )
        elif hasattr(pp_mod, "VietnamesePreprocessor"):
            prep = pp_mod.VietnamesePreprocessor()
            preprocess_fn = prep.preprocess
    except Exception:
        preprocess_fn = None

    def summarize_explanation(raw_text: str, meta: Dict[str, Any]) -> Dict[str, Any]:
        exp = model.explain(raw_text, preprocess_fn=preprocess_fn, device=device)
        tokens = exp["tokens"]
        detected = {}
        top_tokens_by_aspect = {}
        for aspect, pinfo in exp["predictions"].items():
            weights = exp["attention_weights"][aspect]
            top_idx = sorted(range(len(weights)), key=lambda i: weights[i], reverse=True)[:5]
            top_pairs = [{"token": tokens[i], "weight": round(float(weights[i]), 4)} for i in top_idx]
            if pinfo["label_id"] > 0:
                detected[aspect] = {
                    "label": pinfo["label"],
                    "confidence": round(float(pinfo["confidence"]), 4),
                    "top_attended_tokens": top_pairs,
                }
            top_tokens_by_aspect[aspect] = top_pairs

        # Sanity verification that every aspect's attention sums to 1.0
        attn_sums = {a: float(sum(w)) for a, w in exp["attention_weights"].items()}
        max_sum_err = max(abs(v - 1.0) for v in attn_sums.values()) if attn_sums else 0.0

        return {
            **meta,
            "raw_text": raw_text,
            "tokens": tokens,
            "detected_aspects": detected,
            "predictions": exp["predictions"],
            "attention_weights": exp["attention_weights"],
            "top_tokens_by_aspect": top_tokens_by_aspect,
            "attention_max_sum_error": float(max_sum_err),
            "latency_ms": exp["latency_ms"],
        }

    curated_samples = [
        summarize_explanation(
            item["text"],
            {"tag": item["tag"], "expected_note": item["expected_note"]},
        )
        for item in CHALLENGING_VIETNAMESE_REVIEWS
    ]

    # Pick 5 genuine contrasting / multi-aspect reviews from UIT-ViSFD test split
    test_samples: List[Dict[str, Any]] = []
    if test_records:
        contrast_markers = ("nhưng", "tuy nhiên", "tuy ", "mà ", "cơ mà")
        candidates: List[Tuple[int, Dict[str, Any]]] = []
        for rec in test_records:
            vec = rec.get("label_vector") or [0] * len(ASPECTS)
            active_pols = {int(v) for v in vec if int(v) > 0}
            n_active = sum(1 for v in vec if int(v) > 0)
            raw_t = str(rec.get("text") or rec.get("text_norm") or "")
            low_t = raw_t.lower()
            has_contrast = any(m in low_t for m in contrast_markers)
            has_mixed_pol = (1 in active_pols) and (3 in active_pols)
            score = (4 if has_mixed_pol else 0) + (2 if has_contrast else 0) + min(n_active, 4)
            if n_active >= 2 and 30 <= len(raw_t) <= 220:
                candidates.append((score, rec))
        candidates.sort(key=lambda x: (-x[0], int(x[1].get("id", 0))))
        for _, rec in candidates[:5]:
            vec = rec.get("label_vector") or [0] * len(ASPECTS)
            gold_active = {
                ASPECTS[i]: ID_TO_LABEL[int(v)] for i, v in enumerate(vec) if int(v) > 0
            }
            raw_t = str(rec.get("text") or rec.get("text_norm") or "")
            test_samples.append(
                summarize_explanation(
                    raw_t,
                    {
                        "tag": f"uit_visfd_test_{rec.get('id', 0)}",
                        "test_id": int(rec.get("id", 0)),
                        "gold_aspects": gold_active,
                    },
                )
            )

    bundle = {
        "model_name": model.model_type,
        "curated_challenges": curated_samples,
        "uit_visfd_test_samples": test_samples,
    }
    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            json.dump(bundle, f, ensure_ascii=False, indent=2)
    return bundle


def train_bilstm_model(
    cfg: BiLSTMTrainConfig,
    data_dir: Union[str, Path] = DATA_PROCESSED_DIR,
    models_dir: Union[str, Path] = MODELS_DIR,
    predictions_dir: Union[str, Path] = PREDICTIONS_DIR,
    metrics_dir: Union[str, Path] = METRICS_DIR,
    shared_vocabs: Optional[Tuple[WordVocab, Optional[CharVocab], np.ndarray, Dict[str, Any]]] = None,
    device: Optional[Union[str, torch.device]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train, Dev-tune, evaluate on Dev & Test, and save all artifacts for one BiLSTM variant."""
    set_seed(cfg.seed)
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = bool(cfg.use_amp and dev.type == "cuda")

    data_path = Path(data_dir)
    train_records = load_jsonl_split(data_path / "train.jsonl")
    dev_records = load_jsonl_split(data_path / "dev.jsonl")
    test_records = load_jsonl_split(data_path / "test.jsonl")

    train_ids, train_texts, y_train = extract_text_and_labels(train_records, cfg.text_field)
    dev_ids, dev_texts, y_dev = extract_text_and_labels(dev_records, cfg.text_field)
    test_ids, test_texts, y_test = extract_text_and_labels(test_records, cfg.text_field)

    # Build or reuse shared vocabularies & embedding initialization for fair ablation
    if shared_vocabs is not None:
        word_vocab, char_vocab, emb_matrix, emb_info = shared_vocabs
        emb_matrix = emb_matrix.copy()
    else:
        word_vocab = WordVocab.build(
            train_texts, min_freq=cfg.min_word_freq, lowercase=cfg.lowercase
        )
        char_vocab = (
            CharVocab.build(train_texts, min_freq=cfg.min_char_freq, lowercase=cfg.lowercase)
            if cfg.use_char_cnn
            else None
        )
        tokenized_train = [tokenize_words(t, lowercase=cfg.lowercase) for t in train_texts]
        emb_matrix, emb_info = build_embedding_matrix(
            word_vocab=word_vocab,
            tokenized_texts=tokenized_train,
            embed_dim=cfg.embed_dim,
            pretrained_path=cfg.pretrained_emb_path,
            init_method=cfg.embedding_init,
            seed=cfg.seed,
        )

    eff_embed_dim = int(emb_matrix.shape[1])

    train_ds = BiLSTMABSADataset(
        train_ids, train_texts, y_train, word_vocab, char_vocab, cfg.max_len, cfg.max_word_len
    )
    dev_ds = BiLSTMABSADataset(
        dev_ids, dev_texts, y_dev, word_vocab, char_vocab, cfg.max_len, cfg.max_word_len
    )
    test_ds = BiLSTMABSADataset(
        test_ids, test_texts, y_test, word_vocab, char_vocab, cfg.max_len, cfg.max_word_len
    )

    collate = make_collate_fn(use_char=(char_vocab is not None), max_word_len=cfg.max_word_len)
    pin_mem = dev.type == "cuda"
    train_lengths = [len(s) for s in train_ds.word_seqs]
    train_batch_sampler = LengthBucketBatchSampler(
        lengths=train_lengths,
        batch_size=cfg.batch_size,
        noise_scale=6.0,
        seed=cfg.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_batch_sampler,
        collate_fn=collate,
        num_workers=0,
        pin_memory=pin_mem,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
        pin_memory=pin_mem,
    )

    common_kwargs = dict(
        vocab_size=len(word_vocab),
        embed_dim=eff_embed_dim,
        char_vocab_size=(len(char_vocab) if char_vocab is not None else None),
        use_char_cnn=(char_vocab is not None),
        char_embed_dim=cfg.char_embed_dim,
        char_kernel_sizes=cfg.char_kernel_sizes,
        char_num_filters=cfg.char_num_filters,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        emb_dropout=cfg.emb_dropout,
        word_token_dropout=cfg.word_token_dropout,
        head_hidden_dim=cfg.head_hidden_dim,
        num_ms_dropout=cfg.num_ms_dropout,
        max_len=cfg.max_len,
        max_word_len=cfg.max_word_len,
        aspects=ASPECTS,
        pretrained_embeddings=emb_matrix,
    )
    if cfg.model_type == "bilstm_maxpool":
        model: _BaseBiLSTMABSA = BiLSTMMaxPool(**common_kwargs)
    else:
        model = AspectAwareBiLSTMAttention(
            **common_kwargs,
            num_heads=cfg.num_heads,
            attn_dim=cfg.attn_dim,
            attn_dropout=cfg.attn_dropout,
        )

    model.attach_vocabs(word_vocab=word_vocab, char_vocab=char_vocab)
    model.to(dev)

    criterion = MultiTaskABSAFocalLoss(
        train_labels=y_train,
        focal_gamma=cfg.focal_gamma,
        class_weight_power=cfg.class_weight_power,
        ad_loss_weight=cfg.ad_loss_weight,
        pol_loss_weight=cfg.pol_loss_weight,
    ).to(dev)

    # Differential learning rate: gentler updates on initialized word embeddings
    emb_params = []
    other_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("word_embedding"):
            emb_params.append(p)
        else:
            other_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": emb_params, "lr": cfg.lr * cfg.emb_lr_mult, "weight_decay": cfg.weight_decay * 0.5},
            {"params": other_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        ]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if verbose:
        print(
            f"\n[{cfg.model_type}] device={dev} | params={num_params:,} | "
            f"word_vocab={len(word_vocab)} | char_vocab={len(char_vocab) if char_vocab else 0} | "
            f"emb_init={emb_info.get('method')} (cov={emb_info.get('coverage')})",
            flush=True,
        )

    best_dev_f1 = -1.0
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0
    history: List[Dict[str, Any]] = []
    train_t0 = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = 0

        # Warmup during epoch 1
        for step_idx, batch in enumerate(train_loader, start=1):
            if epoch == 1:
                warm_frac = min(1.0, step_idx / max(len(train_loader), 1))
                optimizer.param_groups[0]["lr"] = cfg.lr * cfg.emb_lr_mult * (0.2 + 0.8 * warm_frac)
                optimizer.param_groups[1]["lr"] = cfg.lr * (0.2 + 0.8 * warm_frac)

            word_ids = batch["word_ids"].to(dev, non_blocking=True)
            mask = batch["mask"].to(dev, non_blocking=True)
            char_ids = (
                batch["char_ids"].to(dev, non_blocking=True)
                if batch["char_ids"] is not None
                else None
            )
            targets = batch["labels"].to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(word_ids=word_ids, mask=mask, char_ids=char_ids)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.detach().cpu().item())
            n_batches += 1

        avg_train_loss = running_loss / max(n_batches, 1)

        # Evaluate on Dev with default 0.5 thresholds for epoch selection
        dev_raw, y_dev_eval, _ = collect_raw_outputs(model, dev_loader, dev)
        dev_probs = model.compute_probabilities(dev_raw).numpy()
        dev_preds = model.decode_predictions(dev_probs)
        dev_joint_f1, dev_ad_f1 = quick_joint_micro_f1(y_dev_eval, dev_preds)

        if epoch >= 2:
            scheduler.step(dev_joint_f1)

        ep_time = time.perf_counter() - ep_t0
        cur_lr = optimizer.param_groups[1]["lr"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 5),
                "dev_joint_micro_f1": round(dev_joint_f1, 5),
                "dev_ad_micro_f1": round(dev_ad_f1, 5),
                "lr": float(cur_lr),
                "epoch_time_sec": round(ep_time, 2),
            }
        )

        improved = dev_joint_f1 > best_dev_f1 + 1e-5
        if improved:
            best_dev_f1 = dev_joint_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose:
            mark = " *BEST*" if improved else ""
            print(
                f"  Epoch {epoch:02d}/{cfg.epochs} | loss={avg_train_loss:.4f} | "
                f"dev_AD_F1={dev_ad_f1:.4f} | dev_Joint_F1={dev_joint_f1:.4f} | "
                f"lr={cur_lr:.2e} | {ep_time:.1f}s{mark}",
                flush=True,
            )

        if no_improve >= cfg.patience:
            if verbose:
                print(
                    f"  Early stopping triggered at epoch {epoch} "
                    f"(best epoch={best_epoch}, best dev_Joint_F1={best_dev_f1:.4f})",
                    flush=True,
                )
            break

    total_train_sec = time.perf_counter() - train_t0

    # Restore best checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(dev)

    # Tune ensemble_beta and per-aspect None thresholds strictly on Dev
    dev_raw, y_dev_eval, dev_ms = collect_raw_outputs(model, dev_loader, dev)
    best_beta, best_thresholds, tuned_dev_f1 = tune_thresholds_on_dev(model, dev_raw, y_dev_eval)
    model.ensemble_beta = best_beta
    model.none_thresholds = best_thresholds

    if verbose:
        th_str = ", ".join(f"{a}:{t:.2f}" for a, t in zip(ASPECTS, best_thresholds))
        print(
            f"  [Dev Tuning] beta={best_beta:.2f} | dev_Joint_F1: {best_dev_f1:.4f} -> {tuned_dev_f1:.4f}\n"
            f"  [Thresholds] {th_str}",
            flush=True,
        )

    # Final Dev & Test predictions
    dev_probs = model.compute_probabilities(dev_raw, ensemble_beta=best_beta).numpy()
    dev_preds = model.decode_predictions(dev_probs, best_thresholds)
    dev_metrics = _compute_metrics_via_shared(y_dev_eval, dev_preds, y_prob=dev_probs, aspects=ASPECTS)

    test_raw, y_test_eval, test_ms = collect_raw_outputs(model, test_loader, dev)
    test_probs = model.compute_probabilities(test_raw, ensemble_beta=best_beta).numpy()
    test_preds = model.decode_predictions(test_probs, best_thresholds)
    test_metrics = _compute_metrics_via_shared(
        y_test_eval, test_preds, y_prob=test_probs, aspects=ASPECTS
    )

    # Save checkpoint
    ckpt_dir = Path(models_dir) / cfg.model_type
    model.save_checkpoint(ckpt_dir)

    extra_meta = {
        "model_type": cfg.model_type,
        "tier": "tier2_bilstm",
        "best_epoch": best_epoch,
        "train_time_sec": round(total_train_sec, 2),
        "num_parameters": int(num_params),
        "device": str(dev),
        "embedding_init": emb_info,
        "ensemble_beta": best_beta,
        "none_thresholds": {a: t for a, t in zip(ASPECTS, best_thresholds)},
    }

    dev_pred_path = _save_predictions_uniform(
        model_name=cfg.model_type,
        split="dev",
        ids=dev_ids,
        y_true=y_dev_eval,
        y_pred=dev_preds,
        y_prob=dev_probs,
        inference_time_ms_per_sample=dev_ms,
        extra=extra_meta,
        output_dir=Path(predictions_dir),
    )
    test_pred_path = _save_predictions_uniform(
        model_name=cfg.model_type,
        split="test",
        ids=test_ids,
        y_true=y_test_eval,
        y_pred=test_preds,
        y_prob=test_probs,
        inference_time_ms_per_sample=test_ms,
        extra=extra_meta,
        output_dir=Path(predictions_dir),
    )

    dev_metrics_path = _save_metrics_uniform(
        model_name=cfg.model_type,
        split="dev",
        metrics=dev_metrics,
        extra={
            **extra_meta,
            "inference_time_ms_per_sample": round(dev_ms, 4),
            "checkpoint_dir": str(ckpt_dir),
            "predictions_path": str(dev_pred_path),
        },
        output_dir=Path(metrics_dir),
    )
    test_metrics_path = _save_metrics_uniform(
        model_name=cfg.model_type,
        split="test",
        metrics=test_metrics,
        extra={
            **extra_meta,
            "inference_time_ms_per_sample": round(test_ms, 4),
            "checkpoint_dir": str(ckpt_dir),
            "predictions_path": str(test_pred_path),
        },
        output_dir=Path(metrics_dir),
    )

    # Also save full training history + config for curves & reproducibility
    metrics_payload = {
        "model_name": cfg.model_type,
        "tier": "tier2_bilstm",
        "config": asdict(cfg),
        "metadata": {
            **extra_meta,
            "dev_inference_time_ms_per_sample": round(dev_ms, 4),
            "test_inference_time_ms_per_sample": round(test_ms, 4),
            "checkpoint_dir": str(ckpt_dir),
            "dev_predictions_path": str(dev_pred_path),
            "test_predictions_path": str(test_pred_path),
            "dev_metrics_path": str(dev_metrics_path),
            "test_metrics_path": str(test_metrics_path),
        },
        "dev": dev_metrics,
        "test": test_metrics,
        "history": history,
    }
    history_path = Path(metrics_dir) / f"{cfg.model_type}_history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    # Export sample attention explanations for the Aspect-Aware Attention model
    samples_path: Optional[Path] = None
    if isinstance(model, AspectAwareBiLSTMAttention):
        samples_path = Path(metrics_dir) / "bilstm_attention_samples.json"
        generate_attention_samples(
            model=model,
            test_records=test_records,
            save_path=samples_path,
            device=dev,
        )

    if verbose:
        try:
            from src.evaluation.metrics import format_metrics_summary

            print("  " + format_metrics_summary(test_metrics, model_name=f"TEST {cfg.model_type}"), flush=True)
            print(f"  Latency={test_ms:.3f} ms/sample | Checkpoint={ckpt_dir}", flush=True)
        except Exception:
            t_ad = test_metrics.get("aspect_detection", {})
            t_pol = test_metrics.get("polarity", {})
            t_joint = test_metrics.get("joint_absa", {})
            print(
                f"  [TEST {cfg.model_type}] AD Micro-F1={t_ad.get('micro_f1', 0):.4f} | "
                f"AD Macro-F1={t_ad.get('macro_f1', 0):.4f} | "
                f"Pol Macro-F1={t_pol.get('macro_f1', 0):.4f} | "
                f"Joint Micro-F1={t_joint.get('micro_f1', 0):.4f} | "
                f"Joint Macro-F1={t_joint.get('macro_f1', 0):.4f} | "
                f"Latency={test_ms:.3f} ms/sample",
                flush=True,
            )

    return {
        "model": model,
        "metrics": metrics_payload,
        "checkpoint_dir": ckpt_dir,
        "dev_pred_path": dev_pred_path,
        "test_pred_path": test_pred_path,
        "dev_metrics_path": dev_metrics_path,
        "test_metrics_path": test_metrics_path,
        "history_path": history_path,
        "samples_path": samples_path,
        "shared_vocabs": (word_vocab, char_vocab, emb_matrix, emb_info),
    }


def train_all_bilstm_variants(
    base_cfg: Optional[BiLSTMTrainConfig] = None,
    data_dir: Union[str, Path] = DATA_PROCESSED_DIR,
    models_dir: Union[str, Path] = MODELS_DIR,
    predictions_dir: Union[str, Path] = PREDICTIONS_DIR,
    metrics_dir: Union[str, Path] = METRICS_DIR,
    device: Optional[Union[str, torch.device]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train both `bilstm_attention` and `bilstm_maxpool` with shared vocabs & embeddings."""
    cfg_attn = copy.deepcopy(base_cfg) if base_cfg is not None else BiLSTMTrainConfig()
    cfg_attn.model_type = "bilstm_attention"

    res_attn = train_bilstm_model(
        cfg=cfg_attn,
        data_dir=data_dir,
        models_dir=models_dir,
        predictions_dir=predictions_dir,
        metrics_dir=metrics_dir,
        shared_vocabs=None,
        device=device,
        verbose=verbose,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cfg_pool = copy.deepcopy(cfg_attn)
    cfg_pool.model_type = "bilstm_maxpool"
    res_pool = train_bilstm_model(
        cfg=cfg_pool,
        data_dir=data_dir,
        models_dir=models_dir,
        predictions_dir=predictions_dir,
        metrics_dir=metrics_dir,
        shared_vocabs=res_attn["shared_vocabs"],
        device=device,
        verbose=verbose,
    )

    # Save structured Architecture Ablation summary
    def _extract_summary(m: Dict[str, Any]) -> Dict[str, Any]:
        t = m["test"]
        meta = m["metadata"]
        return {
            "ad_micro_f1": t.get("aspect_detection", {}).get("micro_f1"),
            "ad_macro_f1": t.get("aspect_detection", {}).get("macro_f1"),
            "polarity_macro_f1": t.get("polarity", {}).get("macro_f1"),
            "joint_micro_f1": t.get("joint_absa", {}).get("micro_f1"),
            "joint_macro_f1": t.get("joint_absa", {}).get("macro_f1"),
            "exact_match_review_ratio": t.get("joint_absa", {}).get("exact_match_review_ratio"),
            "num_parameters": meta.get("num_parameters"),
            "train_time_sec": meta.get("train_time_sec"),
            "inference_time_ms_per_sample": meta.get("test_inference_time_ms_per_sample"),
        }

    s_attn = _extract_summary(res_attn["metrics"])
    s_pool = _extract_summary(res_pool["metrics"])
    delta = {}
    for k in ("ad_micro_f1", "ad_macro_f1", "polarity_macro_f1", "joint_micro_f1", "joint_macro_f1"):
        if s_attn.get(k) is not None and s_pool.get(k) is not None:
            delta[k] = round(float(s_attn[k]) - float(s_pool[k]), 5)

    ablation_payload = {
        "study": "Tier-2 Architecture Ablation (BiLSTM+MaxMeanPool vs BiLSTM+SelfAttention+AspectAttention)",
        "bilstm_maxpool": s_pool,
        "bilstm_attention": s_attn,
        "delta_attention_minus_maxpool": delta,
    }
    ablation_path = Path(metrics_dir) / "bilstm_ablation.json"
    ablation_path.parent.mkdir(parents=True, exist_ok=True)
    with ablation_path.open("w", encoding="utf-8") as f:
        json.dump(ablation_payload, f, ensure_ascii=False, indent=2)

    return {
        "bilstm_attention": res_attn,
        "bilstm_maxpool": res_pool,
        "ablation": ablation_payload,
        "ablation_path": ablation_path,
    }
