"""Unified inference engine for the Vietnamese ABSA (UIT-ViSFD) 3-tier system."""

from src.inference.predictor import (
    ASPECTS,
    ID_TO_LABEL,
    LABEL_TO_ID,
    MODEL_REGISTRY,
    UnifiedABSAPredictor,
)

__all__ = [
    "ASPECTS",
    "ID_TO_LABEL",
    "LABEL_TO_ID",
    "MODEL_REGISTRY",
    "UnifiedABSAPredictor",
]
