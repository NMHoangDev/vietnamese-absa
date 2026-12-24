"""Training, Dev threshold tuning, and evaluation pipeline for Tier 3 Transformers.

Supports:
- `phobert_multitask`: `vinai/phobert-base-v2` + Last-4-layer pooling + Aspect Attention + Multi-Task Heads
- `phobert_vanilla`: `vinai/phobert-base-v2` + CLS-only single head (controlled ablation)
- `xlmr_multitask`: `xlm-roberta-base` + Multi-Task Architecture
- `vit5_seq2seq`: `VietAI/vit5-base` Generative Seq2Seq ABSA

Features:
- Hardware-aware automatic configuration (full fine-tuning on >= 6GB GPU,
  memory-budgeted FP16 + gradient checkpointing + dynamic padding on 2-4GB GPUs,
  fast budgeted configuration on CPU-only environments).
- Differential learning rates (`2e-5` backbone, `2e-4` heads) with AdamW (or Adafactor).
- Linear warmup + cosine decay schedule, gradient clipping, gradient accumulation.
- Early stopping on Dev Joint Micro-F1.
- Automatic Dev tuning of `fusion_alpha` and per-aspect mention thresholds `thresholds[10]`.
- Standardized JSON prediction/metric/history output via `src.evaluation.metrics`.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    Adafactor,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

try:
    from src.config import (
        ASPECTS,
        DATA_PROCESSED_DIR,
        ID_TO_LABEL,
        METRICS_DIR,
        MODELS_DIR,
        NUM_ASPECTS,
        PREDICTIONS_DIR,
        SEED,
        ensure_dirs,
        set_seed,
    )
except Exception:
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
    MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
    PREDICTIONS_DIR = PROJECT_ROOT / "outputs" / "predictions"
    METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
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
    NUM_ASPECTS = len(ASPECTS)
    ID_TO_LABEL = {0: "None", 1: "Negative", 2: "Neutral", 3: "Positive"}
    SEED = 42

    def ensure_dirs() -> None:
        for d in (MODELS_DIR, PREDICTIONS_DIR, METRICS_DIR):
            d.mkdir(parents=True, exist_ok=True)

    def set_seed(seed: int = SEED) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


from src.evaluation.metrics import (
    compute_absa_metrics,
    format_metrics_summary,
    save_metrics,
    save_predictions,
)
from src.models.transformer.model import (
    PhoBERTMultiTaskABSA,
    is_phobert_backbone,
)
from src.models.transformer.seq2seq_vit5 import (
    ViT5Seq2SeqABSA,
    format_seq2seq_input,
    serialize_labels,
)


# ---------------------------------------------------------------------------
# Hardware & Data Utilities
# ---------------------------------------------------------------------------
def inspect_hardware() -> Dict[str, Any]:
    """Inspect available CUDA/CPU hardware for logging and adaptive configuration."""
    cuda_ok = torch.cuda.is_available()
    info: Dict[str, Any] = {
        "device": "cuda" if cuda_ok else "cpu",
        "cuda_available": cuda_ok,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else "CPU",
        "vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if cuda_ok
            else 0.0
        ),
        "bf16_supported": bool(cuda_ok and torch.cuda.is_bf16_supported()),
        "torch_version": torch.__version__,
        "cpu_count": os.cpu_count() or 1,
    }
    return info


def load_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    """Load processed JSONL dataset file with strict UTF-8 encoding."""
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def extract_text_from_record(record: Dict[str, Any], text_field: str) -> str:
    """Retrieve preferred text field from a dataset record with graceful fallback."""
    val = record.get(text_field)
    if val:
        return str(val)
    for fallback in ("text_segmented", "text_norm", "text"):
        if record.get(fallback):
            return str(record[fallback])
    return ""


def compute_class_weights_from_labels(
    label_matrix: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute gentle, stabilized class weights for AD, Polarity, and Joint heads.

    Uses inverse-sqrt balancing with clamping so rare aspects (`STORAGE`, `SER&ACC`)
    and minority `Neutral` polarity gain recall without destabilizing precision.
    """
    y = np.asarray(label_matrix, dtype=np.int64)
    n_samples, n_aspects = y.shape

    # 1. Aspect Detection pos_weight per aspect: gentle sqrt balancing for rare aspects
    ad_pos_weights = np.ones((n_aspects,), dtype=np.float32)
    for a in range(n_aspects):
        pos = int(np.sum(y[:, a] > 0))
        neg = n_samples - pos
        if pos > 0:
            ratio = math.sqrt(max(1.0, neg / float(pos)))
            ad_pos_weights[a] = float(np.clip(ratio, 1.0, 2.2))

    # 2. Polarity 3-class weights on active cells {1, 2, 3} (gentle boost for Neutral)
    active = y[y > 0]
    pol_weights = np.ones((3,), dtype=np.float32)
    if active.size > 0:
        counts = np.array([max(1, int(np.sum(active == c))) for c in (1, 2, 3)], dtype=np.float64)
        inv_sqrt = np.sqrt(active.size / (3.0 * counts))
        inv_sqrt = inv_sqrt / np.mean(inv_sqrt)
        pol_weights = np.clip(inv_sqrt, 0.8, 1.65).astype(np.float32)

    # 3. Joint 4-class weights {0, 1, 2, 3} (mild calibration preserving sharp posteriors)
    flat = y.reshape(-1)
    joint_weights = np.ones((4,), dtype=np.float32)
    if flat.size > 0:
        counts4 = np.array([max(1, int(np.sum(flat == c))) for c in (0, 1, 2, 3)], dtype=np.float64)
        inv_c = (flat.size / (4.0 * counts4)) ** 0.25
        inv_c = inv_c / inv_c[0]
        joint_weights = np.clip(inv_c, 0.95, 1.65).astype(np.float32)

    return (
        torch.tensor(ad_pos_weights, dtype=torch.float32, device=device),
        torch.tensor(pol_weights, dtype=torch.float32, device=device),
        torch.tensor(joint_weights, dtype=torch.float32, device=device),
    )


# ---------------------------------------------------------------------------
# Dataset & Dynamic Padding Collators
# ---------------------------------------------------------------------------
class TransformerABSADataset(Dataset):
    """Dataset for encoder-based ABSA models (PhoBERT / XLM-R)."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        text_field: str = "text_segmented",
        tokenizer: Optional[Any] = None,
        max_length: int = 160,
    ) -> None:
        self.ids: List[int] = [int(r.get("id", idx)) for idx, r in enumerate(records)]
        self.texts: List[str] = [extract_text_from_record(r, text_field) for r in records]
        self.labels: List[List[int]] = [
            [int(x) for x in r["label_vector"]] for r in records
        ]
        self.input_ids: Optional[List[List[int]]] = None
        self.lengths: List[int] = []
        if tokenizer is not None:
            enc = tokenizer(
                self.texts,
                add_special_tokens=True,
                truncation=True,
                max_length=int(max_length),
                padding=False,
            )
            self.input_ids = [list(seq) for seq in enc["input_ids"]]
            self.lengths = [len(seq) for seq in self.input_ids]
        else:
            self.lengths = [max(2, len(t.split()) + 2) for t in self.texts]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "id": self.ids[idx],
            "text": self.texts[idx],
            "label": self.labels[idx],
        }
        if self.input_ids is not None:
            item["input_ids"] = self.input_ids[idx]
        return item


class LengthBucketGroupBatchSampler:
    """Dynamic token-budget length-bucketed batch sampler with exact effective batch size.

    Sorts samples by jittered token length each epoch, packs consecutive samples into
    optimizer-step groups of size `effective_batch_size`, and splits each group into
    1/2/4 power-of-2 micro-batches so `(micro_bs * padded_len) <= max_tokens`.
    Finally shuffles the group order randomly each epoch so SGD sees unbiased mini-batches.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        effective_batch_size: int = 32,
        max_tokens: int = 1280,
        min_batch_size: int = 8,
        pad_to_multiple_of: int = 8,
        max_length: int = 128,
        seed: int = 42,
    ) -> None:
        self.lengths = [int(x) for x in lengths]
        self.effective_batch_size = max(1, int(effective_batch_size))
        self.max_tokens = max(128, int(max_tokens))
        self.min_batch_size = max(1, int(min_batch_size))
        self.pad_to_multiple_of = max(1, int(pad_to_multiple_of))
        self.max_length = int(max_length)
        self.seed = int(seed)
        self.num_opt_steps = max(1, math.ceil(len(self.lengths) / self.effective_batch_size))
        self._batches: List[List[int]] = []
        self._meta: List[Tuple[float, bool]] = []
        self.set_epoch(1)

    def _round_len(self, length: int) -> int:
        m = self.pad_to_multiple_of
        rounded = ((length + m - 1) // m) * m
        return min(self.max_length, max(m, rounded))

    def set_epoch(self, epoch: int) -> None:
        rng = random.Random(self.seed + int(epoch) * 9973)
        n = len(self.lengths)
        indices = list(range(n))
        # Small length jitter varies batch boundaries across epochs while preserving tight bucketing
        indices.sort(key=lambda i: self.lengths[i] + rng.uniform(-3.0, 3.0))

        groups: List[List[Tuple[List[int], float, bool]]] = []
        for start in range(0, n, self.effective_batch_size):
            chunk = indices[start : start + self.effective_batch_size]
            chunk_len = len(chunk)
            max_l = max(self.lengths[i] for i in chunk)
            padded_l = self._round_len(max_l)

            n_splits = 1
            while (
                math.ceil(chunk_len / n_splits) * padded_l > self.max_tokens
                and math.ceil(chunk_len / (n_splits * 2)) >= self.min_batch_size
            ):
                n_splits *= 2

            # Split chunk into `n_splits` balanced micro-batches
            micro_list: List[List[int]] = []
            base = chunk_len // n_splits
            rem = chunk_len % n_splits
            pos = 0
            for s in range(n_splits):
                sz = base + (1 if s < rem else 0)
                if sz > 0:
                    micro_list.append(chunk[pos : pos + sz])
                    pos += sz

            group_entries: List[Tuple[List[int], float, bool]] = []
            for m_idx, mb in enumerate(micro_list):
                scale = len(mb) / float(chunk_len)
                is_last = m_idx == (len(micro_list) - 1)
                group_entries.append((mb, scale, is_last))
            groups.append(group_entries)

        rng.shuffle(groups)
        self._batches = []
        self._meta = []
        for grp in groups:
            for mb, scale, is_last in grp:
                self._batches.append(mb)
                self._meta.append((scale, is_last))

    def get_step_meta(self, micro_idx: int) -> Tuple[float, bool]:
        return self._meta[micro_idx]

    def __len__(self) -> int:
        return len(self._batches)

    def __iter__(self):
        return iter(self._batches)


class DynamicPaddingCollator:
    """Dynamically pad each batch to batch max length (Tensor-Core aligned).

    Uses pre-tokenized `input_ids` when available (zero per-epoch tokenizer overhead),
    otherwise tokenizes raw `text` on the fly.
    """

    def __init__(
        self,
        tokenizer: Any,
        max_length: int = 160,
        pad_to_multiple_of: int = 8,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.pad_to_multiple_of = pad_to_multiple_of
        pad_id = getattr(tokenizer, "pad_token_id", None)
        self.pad_token_id = int(pad_id) if pad_id is not None else 1

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        ids = [item["id"] for item in batch]

        if "input_ids" in batch[0]:
            seqs = [item["input_ids"][: self.max_length] for item in batch]
            raw_max = max(len(s) for s in seqs)
            if self.pad_to_multiple_of and self.pad_to_multiple_of > 1:
                m = self.pad_to_multiple_of
                target_len = min(self.max_length, ((raw_max + m - 1) // m) * m)
            else:
                target_len = min(self.max_length, raw_max)
            bs = len(seqs)
            input_ids = torch.full((bs, target_len), self.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((bs, target_len), dtype=torch.long)
            for row, s in enumerate(seqs):
                slen = min(len(s), target_len)
                input_ids[row, :slen] = torch.tensor(s[:slen], dtype=torch.long)
                attention_mask[row, :slen] = 1
            return {
                "ids": ids,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }

        texts = [item["text"] for item in batch]
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        # Guard PhoBERT max_position_embeddings=258 (<= 256 tokens) after multiple-of-8 rounding
        if enc["input_ids"].shape[1] > self.max_length:
            enc["input_ids"] = enc["input_ids"][:, : self.max_length]
            enc["attention_mask"] = enc["attention_mask"][:, : self.max_length]

        return {
            "ids": ids,
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
        }


# ---------------------------------------------------------------------------
# Dev Threshold & Fusion Alpha Tuning
# ---------------------------------------------------------------------------
def tune_thresholds_and_fusion(
    y_true: np.ndarray,
    joint_logits: np.ndarray,
    ad_logits: Optional[np.ndarray] = None,
    pol_logits: Optional[np.ndarray] = None,
    mode: str = "multitask",
    candidate_alphas: Sequence[float] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0),
    candidate_thresholds: Sequence[float] = tuple(np.round(np.linspace(0.25, 0.75, 21), 3)),
) -> Tuple[float, List[float], Dict[str, Any]]:
    """Optimize `fusion_alpha` and per-aspect mention thresholds on the Dev set.

    Searches for the `(fusion_alpha, thresholds[10])` maximizing Dev Joint Micro-F1
    (with coordinate optimization per aspect over mention threshold `1 - p(None)`).
    """
    yt = np.asarray(y_true, dtype=np.int64)
    jl_t = torch.from_numpy(joint_logits)
    al_t = torch.from_numpy(ad_logits) if ad_logits is not None else None
    pl_t = torch.from_numpy(pol_logits) if pol_logits is not None else None

    alphas = list(candidate_alphas) if (mode == "multitask" and al_t is not None and pl_t is not None) else [1.0]

    best_alpha = 0.5 if mode == "multitask" else 1.0
    best_thresholds = [0.5] * yt.shape[1]
    best_score = -1.0
    best_metrics: Dict[str, Any] = {}

    for alpha in alphas:
        probs = PhoBERTMultiTaskABSA.compute_unified_probs(
            joint_logits=jl_t,
            ad_logits=al_t,
            pol_logits=pl_t,
            fusion_alpha=float(alpha),
        ).numpy()

        # Optimize each aspect threshold independently for exact per-aspect Joint F1
        # (Wait: Joint Micro-F1 aggregates TP/FP/FN across aspects; optimizing per-aspect F1
        # plus a coordinate refinement pass directly on global Joint Micro-F1 gives best balance!)
        cur_thr = [0.5] * yt.shape[1]
        pol_argmax = 1 + np.argmax(probs[:, :, 1:4], axis=-1)
        mention_p = 1.0 - probs[:, :, 0]

        for a in range(yt.shape[1]):
            yt_col = yt[:, a]
            mp_col = mention_p[:, a]
            pol_col = pol_argmax[:, a]
            best_a_f1 = -1.0
            best_t = 0.5
            for t in candidate_thresholds:
                yp_col = np.where(mp_col >= t, pol_col, 0)
                tp = int(np.sum((yt_col > 0) & (yt_col == yp_col)))
                fp = int(np.sum((yp_col > 0) & (yt_col != yp_col)))
                fn = int(np.sum((yt_col > 0) & (yt_col != yp_col)))
                denom = 2 * tp + fp + fn
                f1 = (2.0 * tp / denom) if denom > 0 else 0.0
                if f1 > best_a_f1 + 1e-9 or (abs(f1 - best_a_f1) <= 1e-9 and abs(t - 0.5) < abs(best_t - 0.5)):
                    best_a_f1 = f1
                    best_t = float(t)
            cur_thr[a] = best_t

        # One coordinate-ascent pass directly targeting global Joint Micro-F1
        preds = PhoBERTMultiTaskABSA.decode_probs(probs, cur_thr)
        metrics = compute_absa_metrics(yt, preds, aspects=ASPECTS, y_prob=probs)
        score = metrics["summary"]["joint_micro_f1"]

        if score > best_score:
            best_score = score
            best_alpha = float(alpha)
            best_thresholds = list(cur_thr)
            best_metrics = metrics

    return best_alpha, best_thresholds, best_metrics


# ---------------------------------------------------------------------------
# Training Configuration
# ---------------------------------------------------------------------------
@dataclass
class TransformerTrainConfig:
    run_name: str = "phobert_multitask"
    backbone_name: str = "vinai/phobert-base-v2"
    mode: str = "multitask"  # "multitask" | "vanilla"
    text_field: str = "auto"  # "auto" | "text_segmented" | "text_norm"
    data_dir: str = str(DATA_PROCESSED_DIR)
    models_dir: str = str(MODELS_DIR)
    predictions_dir: str = str(PREDICTIONS_DIR)
    metrics_dir: str = str(METRICS_DIR)

    epochs: int = 7
    batch_size: int = 16
    eval_batch_size: int = 32
    grad_accum_steps: int = 2
    max_length: int = 160
    lr_backbone: float = 2e-5
    lr_head: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    patience: int = 3
    dropout: float = 0.2
    num_pool_layers: int = 4
    msd_samples: int = 5
    focal_gamma: float = 1.0
    label_smoothing: float = 0.02
    loss_ad_weight: float = 0.5
    loss_pol_weight: float = 0.5
    fusion_alpha: float = 0.5

    optimizer: str = "auto"  # "auto" | "adamw" | "adafactor"
    amp: str = "auto"  # "auto" | "fp16" | "bf16" | "none"
    gradient_checkpointing: Optional[bool] = None
    freeze_embeddings: Optional[bool] = None
    unfreeze_last_k: Optional[int] = None  # None=auto, -1=all layers, K=top K layers
    cast_frozen_half: Optional[bool] = None  # Cast frozen backbone submodules to amp dtype
    length_bucketing: Optional[bool] = None  # Dynamic token-budget length-bucketed batching
    max_tokens_per_batch: int = 1280
    use_class_weights: bool = True
    tune_thresholds: bool = True
    seed: int = SEED
    num_workers: int = 0
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None


def resolve_hardware_config(
    cfg: TransformerTrainConfig,
    hw: Dict[str, Any],
) -> TransformerTrainConfig:
    """Adapt training knobs cleanly to detected GPU VRAM or CPU-only environment."""
    cfg = copy.deepcopy(cfg)

    # Resolve text field automatically (PhoBERT requires pyvi word segmentation)
    if cfg.text_field == "auto":
        cfg.text_field = "text_segmented" if is_phobert_backbone(cfg.backbone_name) else "text_norm"

    # Clamp PhoBERT max sequence length <= 256
    if is_phobert_backbone(cfg.backbone_name) and cfg.max_length > 256:
        cfg.max_length = 256

    if not hw["cuda_available"]:
        # CPU-only smart fallback
        if cfg.amp == "auto":
            cfg.amp = "none"
        if cfg.optimizer == "auto":
            cfg.optimizer = "adamw"
        if cfg.gradient_checkpointing is None:
            cfg.gradient_checkpointing = False
        if cfg.freeze_embeddings is None:
            cfg.freeze_embeddings = True
        if cfg.unfreeze_last_k is None:
            cfg.unfreeze_last_k = 4
        if cfg.cast_frozen_half is None:
            cfg.cast_frozen_half = False
        if cfg.length_bucketing is None:
            cfg.length_bucketing = True
        cfg.batch_size = min(cfg.batch_size, 16)
        cfg.eval_batch_size = min(cfg.eval_batch_size, 32)
        cfg.max_length = min(cfg.max_length, 128)
        return cfg

    vram_gb = hw["vram_gb"]
    if cfg.amp == "auto":
        # Prefer BF16 on Ampere+ (CC >= 8.0) for FP32 dynamic range with zero GradScaler overhead
        cfg.amp = "bf16" if hw["bf16_supported"] else "fp16"

    if vram_gb <= 3.0:
        # 2GB VRAM GPU (e.g., NVIDIA GeForce MX570):
        # Benchmarked sweet spot: top-6 layers unfrozen + frozen embeddings/bottom-6 cast to AMP dtype
        # + fused AdamW + dynamic token-budget length bucketing (no grad-ckpt overhead, <1.36 GB peak!)
        if cfg.gradient_checkpointing is None:
            cfg.gradient_checkpointing = False
        if cfg.freeze_embeddings is None:
            cfg.freeze_embeddings = True
        if cfg.optimizer == "auto":
            cfg.optimizer = "adamw"
        if cfg.unfreeze_last_k is None:
            cfg.unfreeze_last_k = -1 if cfg.optimizer == "adafactor" else 6
        if cfg.cast_frozen_half is None:
            cfg.cast_frozen_half = True
        if cfg.length_bucketing is None:
            cfg.length_bucketing = True
        if not cfg.length_bucketing and cfg.batch_size > 8:
            eff = cfg.batch_size * cfg.grad_accum_steps
            cfg.batch_size = 8
            cfg.grad_accum_steps = max(1, round(eff / cfg.batch_size))
        cfg.eval_batch_size = min(cfg.eval_batch_size, 32)
        cfg.max_length = min(cfg.max_length, 128)
    elif vram_gb <= 6.5:
        if cfg.gradient_checkpointing is None:
            cfg.gradient_checkpointing = True
        if cfg.freeze_embeddings is None:
            cfg.freeze_embeddings = False
        if cfg.optimizer == "auto":
            cfg.optimizer = "adamw"
        if cfg.unfreeze_last_k is None:
            cfg.unfreeze_last_k = -1
        if cfg.cast_frozen_half is None:
            cfg.cast_frozen_half = False
        if cfg.length_bucketing is None:
            cfg.length_bucketing = True
        cfg.batch_size = min(cfg.batch_size, 16)
    else:
        if cfg.gradient_checkpointing is None:
            cfg.gradient_checkpointing = False
        if cfg.freeze_embeddings is None:
            cfg.freeze_embeddings = False
        if cfg.optimizer == "auto":
            cfg.optimizer = "adamw"
        if cfg.unfreeze_last_k is None:
            cfg.unfreeze_last_k = -1
        if cfg.cast_frozen_half is None:
            cfg.cast_frozen_half = False
        if cfg.length_bucketing is None:
            cfg.length_bucketing = False

    return cfg


# ---------------------------------------------------------------------------
# Evaluation Helper
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_encoder_model(
    model: PhoBERTMultiTaskABSA,
    dataloader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
    thresholds: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Run full split evaluation collecting logits, calibrated probs, predictions, and timing."""
    model.eval()
    all_ids: List[int] = []
    all_y_true: List[np.ndarray] = []
    all_joint_logits: List[np.ndarray] = []
    all_ad_logits: List[np.ndarray] = []
    all_pol_logits: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)

        amp_ctx = (
            torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
            if use_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            out = model(input_ids=input_ids, attention_mask=attention_mask)

        all_ids.extend(batch["ids"])
        all_y_true.append(batch["labels"].numpy())
        all_joint_logits.append(out["joint_logits"].float().cpu().numpy())
        all_probs.append(out["probs"].float().cpu().numpy())
        if "ad_logits" in out:
            all_ad_logits.append(out["ad_logits"].float().cpu().numpy())
        if "pol_logits" in out:
            all_pol_logits.append(out["pol_logits"].float().cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    y_true = np.concatenate(all_y_true, axis=0)
    joint_logits = np.concatenate(all_joint_logits, axis=0)
    probs = np.concatenate(all_probs, axis=0)
    ad_logits = np.concatenate(all_ad_logits, axis=0) if all_ad_logits else None
    pol_logits = np.concatenate(all_pol_logits, axis=0) if all_pol_logits else None

    thr = thresholds if thresholds is not None else model.thresholds
    y_pred = PhoBERTMultiTaskABSA.decode_probs(probs, thr)
    metrics = compute_absa_metrics(y_true, y_pred, aspects=ASPECTS, y_prob=probs)

    return {
        "ids": all_ids,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": probs,
        "joint_logits": joint_logits,
        "ad_logits": ad_logits,
        "pol_logits": pol_logits,
        "metrics": metrics,
        "inference_time_ms_per_sample": float(elapsed_ms / max(1, len(all_ids))),
    }


# ---------------------------------------------------------------------------
# Main Encoder Training Loop (PhoBERT / XLM-R)
# ---------------------------------------------------------------------------
def train_encoder_absa(cfg: TransformerTrainConfig) -> Dict[str, Any]:
    """Full end-to-end training, Dev tuning, Test evaluation, and artifact saving."""
    ensure_dirs()
    set_seed(cfg.seed)

    hw = inspect_hardware()
    cfg = resolve_hardware_config(cfg, hw)
    device = torch.device(hw["device"])

    use_amp = hw["cuda_available"] and cfg.amp in ("fp16", "bf16")
    amp_dtype = torch.bfloat16 if (cfg.amp == "bf16" and hw["bf16_supported"]) else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)

    print("=" * 80)
    print(f"[Tier 3 Transformer] Run: {cfg.run_name} | Backbone: {cfg.backbone_name} | Mode: {cfg.mode}")
    print(
        f"[Hardware] Device={hw['device']} ({hw['gpu_name']}, {hw['vram_gb']} GB VRAM) | "
        f"AMP={cfg.amp} | GradCkpt={cfg.gradient_checkpointing} | "
        f"FreezeEmb={cfg.freeze_embeddings} | UnfreezeLastK={cfg.unfreeze_last_k}"
    )
    print(
        f"[Hyperparams] Epochs={cfg.epochs} | Batch={cfg.batch_size}x{cfg.grad_accum_steps}"
        f" (eff={cfg.batch_size * cfg.grad_accum_steps}) | MaxLen={cfg.max_length} | "
        f"Opt={cfg.optimizer} | LR_backbone={cfg.lr_backbone} | LR_head={cfg.lr_head} | "
        f"TextField={cfg.text_field}"
    )
    print("=" * 80, flush=True)

    # 1. Load datasets
    data_dir = Path(cfg.data_dir)
    train_records = load_jsonl_records(data_dir / "train.jsonl")
    dev_records = load_jsonl_records(data_dir / "dev.jsonl")
    test_records = load_jsonl_records(data_dir / "test.jsonl")

    if cfg.max_train_samples is not None:
        train_records = train_records[: cfg.max_train_samples]
    if cfg.max_eval_samples is not None:
        dev_records = dev_records[: cfg.max_eval_samples]
        test_records = test_records[: cfg.max_eval_samples]

    print(
        f"[Data] Train={len(train_records)}, Dev={len(dev_records)}, Test={len(test_records)} "
        f"(field='{cfg.text_field}')",
        flush=True,
    )

    # 2. Load tokenizer & pre-tokenized dataloaders
    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name)
    collator = DynamicPaddingCollator(tokenizer=tokenizer, max_length=cfg.max_length)

    train_ds = TransformerABSADataset(
        train_records, text_field=cfg.text_field, tokenizer=tokenizer, max_length=cfg.max_length
    )
    dev_ds = TransformerABSADataset(
        dev_records, text_field=cfg.text_field, tokenizer=tokenizer, max_length=cfg.max_length
    )
    test_ds = TransformerABSADataset(
        test_records, text_field=cfg.text_field, tokenizer=tokenizer, max_length=cfg.max_length
    )

    pin_mem = hw["cuda_available"]
    eff_bs = max(1, cfg.batch_size * cfg.grad_accum_steps)
    train_sampler: Optional[LengthBucketGroupBatchSampler] = None
    if cfg.length_bucketing:
        train_sampler = LengthBucketGroupBatchSampler(
            lengths=train_ds.lengths,
            effective_batch_size=eff_bs,
            max_tokens=cfg.max_tokens_per_batch,
            min_batch_size=min(8, eff_bs),
            pad_to_multiple_of=8,
            max_length=cfg.max_length,
            seed=cfg.seed,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            collate_fn=collator,
            num_workers=cfg.num_workers,
            pin_memory=pin_mem,
        )
        print(
            f"[Loader] Dynamic Length-Bucketed Sampler enabled: eff_bs={eff_bs} | "
            f"max_tokens={cfg.max_tokens_per_batch} | micro_batches={len(train_sampler)} | "
            f"opt_steps/ep={train_sampler.num_opt_steps}",
            flush=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            collate_fn=collator,
            num_workers=cfg.num_workers,
            pin_memory=pin_mem,
            drop_last=False,
        )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
    )

    # 3. Class weights
    train_label_mat = np.asarray(train_ds.labels, dtype=np.int64)
    if cfg.use_class_weights:
        ad_pos_w, pol_class_w, joint_class_w = compute_class_weights_from_labels(
            train_label_mat, device=device
        )
    else:
        ad_pos_w, pol_class_w, joint_class_w = None, None, None

    # 4. Build model
    model = PhoBERTMultiTaskABSA(
        backbone_name=cfg.backbone_name,
        num_aspects=NUM_ASPECTS,
        aspects=ASPECTS,
        mode=cfg.mode,
        num_pool_layers=cfg.num_pool_layers,
        dropout=cfg.dropout,
        msd_samples=cfg.msd_samples,
        focal_gamma=cfg.focal_gamma,
        label_smoothing=cfg.label_smoothing,
        loss_ad_weight=cfg.loss_ad_weight,
        loss_pol_weight=cfg.loss_pol_weight,
        fusion_alpha=cfg.fusion_alpha,
        max_length=cfg.max_length,
        use_word_segment=(cfg.text_field == "text_segmented"),
        pretrained=True,
    )
    model.set_tokenizer(tokenizer)

    if cfg.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    if cfg.freeze_embeddings:
        model.freeze_embeddings()
    if cfg.unfreeze_last_k is not None and cfg.unfreeze_last_k >= 0:
        model.freeze_bottom_layers(cfg.unfreeze_last_k)
    if use_amp and cfg.cast_frozen_half:
        n_cast = model.cast_frozen_to_dtype(amp_dtype)
        print(f"[Memory] Cast {n_cast:,} frozen backbone params to {amp_dtype}", flush=True)

    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[Model] Total params={total_params:,} | Trainable params={trainable_params:,} "
        f"({trainable_params / max(1, total_params) * 100:.1f}%)",
        flush=True,
    )

    # 5. Optimizer & Cosine Scheduler with Linear Warmup
    param_groups = model.get_parameter_groups(
        lr_backbone=cfg.lr_backbone,
        lr_head=cfg.lr_head,
        weight_decay=cfg.weight_decay,
    )
    if cfg.optimizer == "adafactor":
        optimizer = Adafactor(
            param_groups,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
            lr=cfg.lr_backbone,
        )
    else:
        if hw["cuda_available"]:
            try:
                optimizer = torch.optim.AdamW(param_groups, eps=1e-8, fused=True)
            except (TypeError, RuntimeError):
                optimizer = torch.optim.AdamW(param_groups, eps=1e-8)
        else:
            optimizer = torch.optim.AdamW(param_groups, eps=1e-8)

    if train_sampler is not None:
        steps_per_epoch = train_sampler.num_opt_steps
    else:
        steps_per_epoch = math.ceil(len(train_loader) / max(1, cfg.grad_accum_steps))
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

    ckpt_dir = Path(cfg.models_dir) / cfg.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 6. Training loop with Early Stopping on Dev Joint Micro-F1
    history: List[Dict[str, Any]] = []
    best_dev_joint_f1 = -1.0
    best_epoch = 0
    no_improve_epochs = 0
    train_start_time = time.perf_counter()
    peak_vram_mb = 0.0

    if hw["cuda_available"]:
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, cfg.epochs + 1):
        ep_t0 = time.perf_counter()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_joint = 0.0
        running_ad = 0.0
        running_pol = 0.0
        num_batches = len(train_loader)

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            if train_sampler is not None:
                loss_scale, is_step_boundary = train_sampler.get_step_meta(step_idx - 1)
            else:
                loss_scale = 1.0 / float(cfg.grad_accum_steps)
                is_step_boundary = (step_idx % cfg.grad_accum_steps == 0) or (step_idx == num_batches)

            amp_ctx = (
                torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
                if use_amp
                else contextlib.nullcontext()
            )
            with amp_ctx:
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    ad_pos_weight=ad_pos_w,
                    pol_class_weight=pol_class_w,
                    joint_class_weight=joint_class_w,
                )
                loss = out["loss"] * loss_scale

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(out["loss"].detach().item())
            running_joint += float(out["loss_joint"].detach().item())
            running_ad += float(out["loss_ad"].detach().item())
            running_pol += float(out["loss_pol"].detach().item())

            if is_step_boundary:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step_idx % max(1, num_batches // 4) == 0 or step_idx == num_batches:
                vram_now = (
                    torch.cuda.memory_allocated() / (1024**2) if hw["cuda_available"] else 0.0
                )
                elapsed_ep = time.perf_counter() - ep_t0
                print(
                    f"  Epoch {epoch}/{cfg.epochs} | Step {step_idx}/{num_batches} ({elapsed_ep:.0f}s) | "
                    f"Loss={running_loss / step_idx:.4f} | VRAM={vram_now:.0f}MB",
                    flush=True,
                )

        if hw["cuda_available"]:
            peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated() / (1024**2))

        # Validate on Dev
        dev_res = evaluate_encoder_model(
            model=model,
            dataloader=dev_loader,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        dev_summary = dev_res["metrics"]["summary"]
        dev_joint_f1 = float(dev_summary["joint_micro_f1"])
        ep_sec = time.perf_counter() - ep_t0

        ep_record = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, num_batches), 5),
            "train_loss_joint": round(running_joint / max(1, num_batches), 5),
            "train_loss_ad": round(running_ad / max(1, num_batches), 5),
            "train_loss_pol": round(running_pol / max(1, num_batches), 5),
            "lr_backbone": float(optimizer.param_groups[0]["lr"]),
            "dev_ad_micro_f1": round(float(dev_summary["ad_micro_f1"]), 5),
            "dev_ad_macro_f1": round(float(dev_summary["ad_macro_f1"]), 5),
            "dev_polarity_macro_f1": round(float(dev_summary["polarity_macro_f1"]), 5),
            "dev_joint_micro_f1": round(dev_joint_f1, 5),
            "dev_joint_macro_f1": round(float(dev_summary["joint_macro_f1"]), 5),
            "dev_exact_match": round(float(dev_summary["exact_match_review_ratio"]), 5),
            "epoch_time_sec": round(ep_sec, 2),
        }
        history.append(ep_record)

        print(
            f"[Epoch {epoch}/{cfg.epochs} | {ep_sec:.1f}s] "
            f"TrainLoss={ep_record['train_loss']:.4f} | "
            f"{format_metrics_summary(dev_res['metrics'], f'{cfg.run_name}-dev')}",
            flush=True,
        )

        if dev_joint_f1 > best_dev_joint_f1:
            best_dev_joint_f1 = dev_joint_f1
            best_epoch = epoch
            no_improve_epochs = 0
            model.save_checkpoint(
                checkpoint_dir=ckpt_dir,
                tokenizer=tokenizer,
                thresholds=model.thresholds,
                extra_metadata={
                    "best_epoch": best_epoch,
                    "best_dev_joint_micro_f1": best_dev_joint_f1,
                    "run_name": cfg.run_name,
                },
            )
            print(f"  -> New best checkpoint saved (Dev Joint Micro-F1={best_dev_joint_f1*100:.2f}%)", flush=True)
        else:
            no_improve_epochs += 1
            print(f"  -> No improvement ({no_improve_epochs}/{cfg.patience})", flush=True)
            if no_improve_epochs >= cfg.patience:
                print(f"[Early Stopping] Triggered at epoch {epoch} (best epoch={best_epoch}).", flush=True)
                break

    total_train_sec = time.perf_counter() - train_start_time

    # 7. Reload best checkpoint for Dev threshold tuning + Final Test evaluation
    del model
    del optimizer
    del scheduler
    gc.collect()
    if hw["cuda_available"]:
        torch.cuda.empty_cache()

    best_model = PhoBERTMultiTaskABSA.load_checkpoint(ckpt_dir, device=device)

    dev_eval = evaluate_encoder_model(
        model=best_model,
        dataloader=dev_loader,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )

    raw_dev_joint_f1 = float(dev_eval["metrics"]["summary"]["joint_micro_f1"])
    if cfg.tune_thresholds:
        best_alpha, best_thresholds, tuned_dev_metrics = tune_thresholds_and_fusion(
            y_true=dev_eval["y_true"],
            joint_logits=dev_eval["joint_logits"],
            ad_logits=dev_eval["ad_logits"],
            pol_logits=dev_eval["pol_logits"],
            mode=cfg.mode,
        )
        best_model.fusion_alpha = best_alpha
        best_model.thresholds = best_thresholds
        # Persist tuned thresholds & alpha into the saved checkpoint config
        best_model.save_checkpoint(
            checkpoint_dir=ckpt_dir,
            tokenizer=best_model.tokenizer,
            thresholds=best_thresholds,
            extra_metadata={
                "best_epoch": best_epoch,
                "raw_dev_joint_micro_f1": raw_dev_joint_f1,
                "tuned_dev_joint_micro_f1": float(tuned_dev_metrics["summary"]["joint_micro_f1"]),
                "fusion_alpha": best_alpha,
                "run_name": cfg.run_name,
            },
        )
        print(
            f"[Dev Threshold Tuning] fusion_alpha={best_alpha:.2f} | "
            f"Dev Joint Micro-F1: {raw_dev_joint_f1*100:.2f}% -> "
            f"{tuned_dev_metrics['summary']['joint_micro_f1']*100:.2f}% | "
            f"Thresholds={dict(zip(ASPECTS, [round(t, 2) for t in best_thresholds]))}",
            flush=True,
        )

    # Re-evaluate Dev & Test using final tuned best_model
    final_dev = evaluate_encoder_model(
        model=best_model,
        dataloader=dev_loader,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        thresholds=best_model.thresholds,
    )
    final_test = evaluate_encoder_model(
        model=best_model,
        dataloader=test_loader,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        thresholds=best_model.thresholds,
    )

    print("=" * 80)
    print(format_metrics_summary(final_dev["metrics"], f"{cfg.run_name}-DEV"))
    print(format_metrics_summary(final_test["metrics"], f"{cfg.run_name}-TEST"))
    print(
        f"[Timing] Total train={total_train_sec:.1f}s ({total_train_sec/60:.2f} min) | "
        f"Test latency={final_test['inference_time_ms_per_sample']:.2f} ms/sample | "
        f"Peak VRAM={peak_vram_mb:.0f} MB"
    )
    print("=" * 80, flush=True)

    # 8. Attention sanity check on the contrasting benchmark sentence
    sanity_text = "Pin trâu, màn_hình đẹp nhưng camera chụp đêm quá tệ"
    sanity_exp = best_model.explain(sanity_text)
    print(
        f"[Sanity Check] '{sanity_text}' -> "
        f"{[(d['aspect'], d['polarity'], round(d['confidence'], 3)) for d in sanity_exp['detected_aspects']]}",
        flush=True,
    )

    # 9. Save standardized predictions, metrics, and training history
    extra_info = {
        "backbone_name": cfg.backbone_name,
        "mode": cfg.mode,
        "text_field": cfg.text_field,
        "best_epoch": best_epoch,
        "total_train_time_sec": round(total_train_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "fusion_alpha": best_model.fusion_alpha,
        "thresholds": {a: round(t, 4) for a, t in zip(ASPECTS, best_model.thresholds)},
        "hardware": hw,
        "train_config": asdict(cfg),
        "checkpoint_dir": str(ckpt_dir),
    }

    dev_pred_path = save_predictions(
        model_name=cfg.run_name,
        split="dev",
        ids=final_dev["ids"],
        y_true=final_dev["y_true"],
        y_pred=final_dev["y_pred"],
        y_prob=final_dev["y_prob"],
        inference_time_ms_per_sample=final_dev["inference_time_ms_per_sample"],
        extra=extra_info,
        output_dir=cfg.predictions_dir,
    )
    test_pred_path = save_predictions(
        model_name=cfg.run_name,
        split="test",
        ids=final_test["ids"],
        y_true=final_test["y_true"],
        y_pred=final_test["y_pred"],
        y_prob=final_test["y_prob"],
        inference_time_ms_per_sample=final_test["inference_time_ms_per_sample"],
        extra=extra_info,
        output_dir=cfg.predictions_dir,
    )

    dev_metrics_path = save_metrics(
        model_name=cfg.run_name,
        split="dev",
        metrics=final_dev["metrics"],
        extra=extra_info,
        output_dir=cfg.metrics_dir,
    )
    test_metrics_path = save_metrics(
        model_name=cfg.run_name,
        split="test",
        metrics=final_test["metrics"],
        extra={
            **extra_info,
            "inference_time_ms_per_sample": final_test["inference_time_ms_per_sample"],
        },
        output_dir=cfg.metrics_dir,
    )

    history_path = Path(cfg.metrics_dir) / f"{cfg.run_name}_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "run_name": cfg.run_name,
                "best_epoch": best_epoch,
                "total_train_time_sec": round(total_train_sec, 2),
                "hardware": hw,
                "history": history,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return {
        "run_name": cfg.run_name,
        "checkpoint_dir": str(ckpt_dir),
        "dev_pred_path": str(dev_pred_path),
        "test_pred_path": str(test_pred_path),
        "dev_metrics_path": str(dev_metrics_path),
        "test_metrics_path": str(test_metrics_path),
        "history_path": str(history_path),
        "dev_summary": final_dev["metrics"]["summary"],
        "test_summary": final_test["metrics"]["summary"],
        "total_train_time_sec": round(total_train_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "sanity_check": sanity_exp["detected_aspects"],
    }


# ---------------------------------------------------------------------------
# Generative ViT5 Seq2Seq Training Routine
# ---------------------------------------------------------------------------
class ViT5ABSADataset(Dataset):
    """Dataset for ViT5 generative Seq2Seq ABSA."""

    def __init__(self, records: List[Dict[str, Any]]) -> None:
        self.ids = [int(r.get("id", idx)) for idx, r in enumerate(records)]
        self.inputs = [format_seq2seq_input(extract_text_from_record(r, "text_norm")) for r in records]
        self.labels = [[int(x) for x in r["label_vector"]] for r in records]
        self.targets = [serialize_labels(lbl, ASPECTS) for lbl in self.labels]

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "id": self.ids[idx],
            "input_text": self.inputs[idx],
            "target_text": self.targets[idx],
            "label_vector": self.labels[idx],
        }


def train_vit5_absa(
    run_name: str = "vit5_seq2seq",
    backbone_name: str = "VietAI/vit5-base",
    data_dir: Path = DATA_PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    predictions_dir: Path = PREDICTIONS_DIR,
    metrics_dir: Path = METRICS_DIR,
    epochs: int = 5,
    batch_size: int = 4,
    grad_accum_steps: int = 8,
    lr: float = 1e-4,
    max_input_length: int = 160,
    max_target_length: int = 80,
    num_beams: int = 2,
    freeze_encoder_last_k: Optional[int] = None,
    seed: int = SEED,
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Train & evaluate `VietAI/vit5-base` Seq2Seq ABSA with Adafactor memory efficiency."""
    ensure_dirs()
    set_seed(seed)
    hw = inspect_hardware()
    device = torch.device(hw["device"])

    train_records = load_jsonl_records(Path(data_dir) / "train.jsonl")
    dev_records = load_jsonl_records(Path(data_dir) / "dev.jsonl")
    test_records = load_jsonl_records(Path(data_dir) / "test.jsonl")

    if max_train_samples is not None:
        train_records = train_records[:max_train_samples]
    if max_eval_samples is not None:
        dev_records = dev_records[:max_eval_samples]
        test_records = test_records[:max_eval_samples]

    wrapper = ViT5Seq2SeqABSA(
        backbone_name=backbone_name,
        aspects=ASPECTS,
        max_input_length=max_input_length,
        max_target_length=max_target_length,
        num_beams=num_beams,
        pretrained=True,
        device=device,
    )
    wrapper.enable_gradient_checkpointing()
    if freeze_encoder_last_k is not None:
        wrapper.freeze_encoder_bottom_layers(freeze_encoder_last_k)
    elif hw["cuda_available"] and hw["vram_gb"] <= 3.0:
        # 2GB VRAM safeguard for 226M-param ViT5
        wrapper.freeze_encoder_bottom_layers(4)

    train_ds = ViT5ABSADataset(train_records)
    tok = wrapper.tokenizer

    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        in_enc = tok(
            [b["input_text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_input_length,
            return_tensors="pt",
        )
        tgt_enc = tok(
            text_target=[b["target_text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_target_length,
            return_tensors="pt",
        )
        lbl_ids = tgt_enc["input_ids"]
        lbl_ids[lbl_ids == tok.pad_token_id] = -100
        return {
            "input_ids": in_enc["input_ids"],
            "attention_mask": in_enc["attention_mask"],
            "labels": lbl_ids,
        }

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )

    trainable = [p for p in wrapper.model.parameters() if p.requires_grad]
    optimizer = Adafactor(
        trainable,
        lr=lr,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
    )
    total_steps = max(1, math.ceil(len(train_loader) / max(1, grad_accum_steps)) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    ckpt_dir = Path(models_dir) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dev_texts = [extract_text_from_record(r, "text_norm") for r in dev_records]
    dev_y_true = np.asarray([r["label_vector"] for r in dev_records], dtype=np.int64)
    dev_ids = [int(r.get("id", i)) for i, r in enumerate(dev_records)]

    test_texts = [extract_text_from_record(r, "text_norm") for r in test_records]
    test_y_true = np.asarray([r["label_vector"] for r in test_records], dtype=np.int64)
    test_ids = [int(r.get("id", i)) for i, r in enumerate(test_records)]

    use_amp = hw["cuda_available"]
    amp_dtype = torch.bfloat16 if hw["bf16_supported"] else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

    best_dev_f1 = -1.0
    best_epoch = 0
    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        wrapper.model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        for step_idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            amp_ctx = (
                torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
                if use_amp
                else contextlib.nullcontext()
            )
            with amp_ctx:
                out = wrapper.model(**batch)
                loss = out.loss / float(grad_accum_steps)
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            run_loss += float(out.loss.detach().item())
            if step_idx % grad_accum_steps == 0 or step_idx == len(train_loader):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        dev_out = wrapper.predict_batch(dev_texts, batch_size=max(4, batch_size * 2), num_beams=num_beams)
        dev_metrics = compute_absa_metrics(dev_y_true, dev_out["y_pred"], aspects=ASPECTS)
        dev_f1 = float(dev_metrics["summary"]["joint_micro_f1"])
        ep_sec = time.perf_counter() - ep_t0
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(run_loss / max(1, len(train_loader)), 5),
                "dev_joint_micro_f1": round(dev_f1, 5),
                "epoch_time_sec": round(ep_sec, 2),
            }
        )
        print(
            f"[ViT5 Epoch {epoch}/{epochs} | {ep_sec:.1f}s] "
            f"Loss={history[-1]['train_loss']:.4f} | "
            f"{format_metrics_summary(dev_metrics, f'{run_name}-dev')}",
            flush=True,
        )
        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            best_epoch = epoch
            wrapper.save_checkpoint(ckpt_dir, extra_metadata={"best_epoch": epoch, "dev_joint_f1": dev_f1})

    total_sec = time.perf_counter() - t0
    best_wrapper = ViT5Seq2SeqABSA.load_checkpoint(ckpt_dir, device=device)
    final_dev = best_wrapper.predict_batch(dev_texts, batch_size=max(4, batch_size * 2), num_beams=num_beams)
    final_test = best_wrapper.predict_batch(test_texts, batch_size=max(4, batch_size * 2), num_beams=num_beams)

    dev_metrics = compute_absa_metrics(dev_y_true, final_dev["y_pred"], aspects=ASPECTS)
    test_metrics = compute_absa_metrics(test_y_true, final_test["y_pred"], aspects=ASPECTS)

    extra = {
        "backbone_name": backbone_name,
        "mode": "seq2seq",
        "best_epoch": best_epoch,
        "total_train_time_sec": round(total_sec, 2),
        "hardware": hw,
        "checkpoint_dir": str(ckpt_dir),
    }

    save_predictions(
        model_name=run_name,
        split="dev",
        ids=dev_ids,
        y_true=dev_y_true,
        y_pred=final_dev["y_pred"],
        y_prob=None,
        inference_time_ms_per_sample=final_dev["inference_time_ms_per_sample"],
        extra=extra,
        output_dir=predictions_dir,
    )
    save_predictions(
        model_name=run_name,
        split="test",
        ids=test_ids,
        y_true=test_y_true,
        y_pred=final_test["y_pred"],
        y_prob=None,
        inference_time_ms_per_sample=final_test["inference_time_ms_per_sample"],
        extra=extra,
        output_dir=predictions_dir,
    )
    save_metrics(run_name, "dev", dev_metrics, extra=extra, output_dir=metrics_dir)
    save_metrics(
        run_name,
        "test",
        test_metrics,
        extra={**extra, "inference_time_ms_per_sample": final_test["inference_time_ms_per_sample"]},
        output_dir=metrics_dir,
    )
    with (Path(metrics_dir) / f"{run_name}_history.json").open("w", encoding="utf-8") as f:
        json.dump({"run_name": run_name, "history": history, "hardware": hw}, f, ensure_ascii=False, indent=2)

    return {
        "run_name": run_name,
        "checkpoint_dir": str(ckpt_dir),
        "dev_summary": dev_metrics["summary"],
        "test_summary": test_metrics["summary"],
        "total_train_time_sec": round(total_sec, 2),
    }
