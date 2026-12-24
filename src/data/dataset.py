"""Dataset I/O, label utilities, and PyTorch Dataset wrapper for UIT-ViSFD."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.config import ASPECTS, DATA_PROCESSED_DIR, LABEL_TO_ID, NUM_ASPECTS, NUM_LABELS
from src.data.download import parse_uit_visfd_label

VALID_SPLITS = ("train", "dev", "test")


def load_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    """Load a UTF-8 JSONL file into a list of dictionaries."""
    records: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: Iterable[Dict[str, Any]], path: Path | str) -> Path:
    """Save an iterable of dictionaries to UTF-8 JSONL (preserving Vietnamese diacritics)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out_path


def load_split(
    split: str,
    processed_dir: Path | str = DATA_PROCESSED_DIR,
) -> List[Dict[str, Any]]:
    """Load one processed UIT-ViSFD split (`train`, `dev`, or `test`)."""
    split_key = split.lower().strip()
    if split_key not in VALID_SPLITS:
        raise ValueError(f"Unknown split '{split}'. Expected one of {VALID_SPLITS}.")
    path = Path(processed_dir) / f"{split_key}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Processed split not found at {path}. Run `python scripts/prepare_data.py` first."
        )
    return load_jsonl(path)


def load_all_splits(
    processed_dir: Path | str = DATA_PROCESSED_DIR,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load all three processed UIT-ViSFD splits (`train`, `dev`, `test`)."""
    return {s: load_split(s, processed_dir=processed_dir) for s in VALID_SPLITS}


def load_dataframe(
    split: str,
    processed_dir: Path | str = DATA_PROCESSED_DIR,
) -> pd.DataFrame:
    """Load a processed split as a pandas DataFrame with aspect columns expanded."""
    records = load_split(split, processed_dir=processed_dir)
    rows = []
    for rec in records:
        row = {
            "id": rec["id"],
            "text": rec["text"],
            "text_norm": rec["text_norm"],
            "text_segmented": rec["text_segmented"],
            "n_stars": rec.get("n_stars"),
        }
        for asp, val in zip(ASPECTS, rec["label_vector"]):
            row[asp] = int(val)
        rows.append(row)
    return pd.DataFrame(rows)


def extract_label_matrix(records: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Extract `[N, 10]` int64 matrix of canonical 4-class labels (`0..3`)."""
    if not records:
        return np.zeros((0, NUM_ASPECTS), dtype=np.int64)
    return np.asarray([rec["label_vector"] for rec in records], dtype=np.int64)


def extract_texts(
    records: Sequence[Dict[str, Any]],
    field: str = "text_segmented",
) -> List[str]:
    """Extract list of strings from records using `text`, `text_norm`, or `text_segmented`."""
    if field not in ("text", "text_norm", "text_segmented"):
        raise ValueError(f"Unsupported text field: {field}")
    return [str(rec[field]) for rec in records]


def compute_class_weights(
    records: Sequence[Dict[str, Any]],
    *,
    smooth: float = 1.0,
    max_weight: float = 15.0,
) -> np.ndarray:
    """Compute inverse-frequency `[10, 4]` class weights per aspect for imbalanced ABSA training."""
    y = extract_label_matrix(records)
    n = max(len(y), 1)
    weights = np.ones((NUM_ASPECTS, NUM_LABELS), dtype=np.float32)
    for a_idx in range(NUM_ASPECTS):
        counts = np.bincount(y[:, a_idx], minlength=NUM_LABELS).astype(np.float64)
        w = n / (NUM_LABELS * (counts + smooth))
        w = w / np.mean(w)
        weights[a_idx] = np.clip(w, 0.2, max_weight).astype(np.float32)
    return weights


def compute_aspect_pos_weights(
    records: Sequence[Dict[str, Any]],
    *,
    max_weight: float = 20.0,
) -> np.ndarray:
    """Compute binary `pos_weight` vector `[10]` (neg_count / pos_count) for BCEWithLogitsLoss."""
    y = extract_label_matrix(records)
    active = (y > LABEL_TO_ID["None"]).astype(np.int64)
    pos = active.sum(axis=0).astype(np.float64)
    neg = (len(y) - pos).astype(np.float64)
    pos_weight = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
    return np.clip(pos_weight, 1.0, max_weight).astype(np.float32)


class UITViSFDDataset:
    """PyTorch-compatible Dataset wrapper for processed UIT-ViSFD JSONL records.

    Works seamlessly with `torch.utils.data.DataLoader`.
    """

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        text_field: str = "text_segmented",
        tokenizer: Optional[Callable[..., Dict[str, Any]]] = None,
        max_length: int = 256,
    ) -> None:
        if text_field not in ("text", "text_norm", "text_segmented"):
            raise ValueError(f"Invalid text_field '{text_field}'.")
        self.records = list(records)
        self.text_field = text_field
        self.tokenizer = tokenizer
        self.max_length = max_length

    @classmethod
    def from_split(
        cls,
        split: str,
        processed_dir: Path | str = DATA_PROCESSED_DIR,
        text_field: str = "text_segmented",
        tokenizer: Optional[Callable[..., Dict[str, Any]]] = None,
        max_length: int = 256,
    ) -> "UITViSFDDataset":
        return cls(
            load_split(split, processed_dir=processed_dir),
            text_field=text_field,
            tokenizer=tokenizer,
            max_length=max_length,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        import torch

        rec = self.records[idx]
        text = str(rec[self.text_field])
        label_vec = torch.tensor(rec["label_vector"], dtype=torch.long)
        aspect_binary = (label_vec > 0).to(torch.float32)

        item: Dict[str, Any] = {
            "id": int(rec["id"]),
            "text": text,
            "labels": label_vec,
            "aspect_binary": aspect_binary,
            "n_stars": -1 if rec.get("n_stars") is None else int(rec["n_stars"]),
        }

        if self.tokenizer is not None:
            encoded = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt",
            )
            for k, v in encoded.items():
                item[k] = v.squeeze(0)

        return item


__all__ = [
    "VALID_SPLITS",
    "load_jsonl",
    "save_jsonl",
    "load_split",
    "load_all_splits",
    "load_dataframe",
    "extract_label_matrix",
    "extract_texts",
    "compute_class_weights",
    "compute_aspect_pos_weights",
    "parse_uit_visfd_label",
    "UITViSFDDataset",
]
