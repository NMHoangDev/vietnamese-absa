"""Shared project configuration and canonical UIT-ViSFD ABSA contract.

All data pipelines, model tiers (Classical ML, BiLSTM-Attention, PhoBERT/ViT5),
evaluation scripts, and Streamlit demo components import constants and paths
from this module to guarantee 100% schema consistency.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List

import numpy as np

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
MODELS_DIR: Path = OUTPUTS_DIR / "models"
PREDICTIONS_DIR: Path = OUTPUTS_DIR / "predictions"
METRICS_DIR: Path = OUTPUTS_DIR / "metrics"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

# ---------------------------------------------------------------------------
# Canonical UIT-ViSFD Label Schema (EXACT ORDER REQUIRED ACROSS ALL MODULES)
# ---------------------------------------------------------------------------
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
ASPECT_TO_ID: Dict[str, int] = {aspect: idx for idx, aspect in enumerate(ASPECTS)}
ID_TO_ASPECT: Dict[int, str] = {idx: aspect for idx, aspect in enumerate(ASPECTS)}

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
NUM_LABELS: int = len(LABEL_TO_ID)

POLARITY_LABELS: List[str] = ["Negative", "Neutral", "Positive"]
POLARITY_TO_ID: Dict[str, int] = {"Negative": 0, "Neutral": 1, "Positive": 2}
ID_TO_POLARITY: Dict[int, str] = {0: "Negative", 1: "Neutral", 2: "Positive"}

# Vietnamese display names for UI and reports
ASPECT_VI_NAMES: Dict[str, str] = {
    "BATTERY": "Pin & Sạc",
    "CAMERA": "Camera",
    "DESIGN": "Thiết kế",
    "FEATURES": "Tính năng",
    "GENERAL": "Tổng quan",
    "PERFORMANCE": "Hiệu năng",
    "PRICE": "Giá cả",
    "SCREEN": "Màn hình",
    "SER&ACC": "Dịch vụ & Phụ kiện",
    "STORAGE": "Bộ nhớ",
}

# ---------------------------------------------------------------------------
# Global Reproducibility
# ---------------------------------------------------------------------------
SEED: int = 42


def ensure_dirs() -> None:
    """Create all standard project data and output directories if absent."""
    for directory in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        OUTPUTS_DIR,
        MODELS_DIR,
        PREDICTIONS_DIR,
        METRICS_DIR,
        FIGURES_DIR,
        REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
