"""Evaluation, statistical testing, error analysis, and visualization package for Vietnamese ABSA."""

from src.evaluation.metrics import (
    ASPECTS,
    ID_TO_LABEL,
    LABEL_TO_ID,
    POLARITY_IDS,
    POLARITY_LABELS,
    compute_absa_metrics,
    format_metrics_summary,
    load_predictions,
    mcnemar_test,
    save_metrics,
    save_predictions,
)

__all__ = [
    "ASPECTS",
    "ID_TO_LABEL",
    "LABEL_TO_ID",
    "POLARITY_IDS",
    "POLARITY_LABELS",
    "compute_absa_metrics",
    "format_metrics_summary",
    "load_predictions",
    "mcnemar_test",
    "save_metrics",
    "save_predictions",
]
