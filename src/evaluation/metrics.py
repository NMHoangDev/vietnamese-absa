"""Standardized evaluation metrics, artifact I/O, and statistical tests for Vietnamese ABSA (UIT-ViSFD).

Shared contract:
- 10 canonical UIT-ViSFD aspects:
  ["BATTERY", "CAMERA", "DESIGN", "FEATURES", "GENERAL",
   "PERFORMANCE", "PRICE", "SCREEN", "SER&ACC", "STORAGE"]
- 4-class labels per aspect:
  0=None, 1=Negative, 2=Neutral, 3=Positive
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    from src.config import (
        ASPECTS,
        ID_TO_LABEL,
        LABEL_TO_ID,
        METRICS_DIR,
        PREDICTIONS_DIR,
    )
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
    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    PREDICTIONS_DIR = _PROJECT_ROOT / "outputs" / "predictions"
    METRICS_DIR = _PROJECT_ROOT / "outputs" / "metrics"

POLARITY_IDS: Tuple[int, int, int] = (1, 2, 3)
POLARITY_LABELS: List[str] = ["Negative", "Neutral", "Positive"]
ALL_CLASS_IDS: Tuple[int, int, int, int] = (0, 1, 2, 3)
ALL_CLASS_LABELS: List[str] = ["None", "Negative", "Neutral", "Positive"]

ArrayLike = Union[np.ndarray, Sequence[Sequence[int]], Any]


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    return precision, recall, f1


def _to_numpy(arr: Any) -> np.ndarray:
    """Convert list, numpy array, or torch Tensor to a numpy array cleanly."""
    if hasattr(arr, "detach") and callable(arr.detach):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr)


def _to_int_matrix(arr: Any, num_aspects: int, name: str) -> np.ndarray:
    mat = _to_numpy(arr)
    if mat.ndim != 2:
        raise ValueError(f"{name} must be 2D of shape (N, {num_aspects}), got shape {mat.shape}.")
    if mat.shape[1] != num_aspects:
        raise ValueError(
            f"{name} second dimension must equal num_aspects={num_aspects}, got {mat.shape[1]}."
        )
    mat_int = mat.astype(np.int64)
    if mat_int.size > 0 and (mat_int.min() < 0 or mat_int.max() > 3):
        raise ValueError(
            f"{name} values must be in {{0, 1, 2, 3}}, got range [{mat_int.min()}, {mat_int.max()}]."
        )
    return mat_int


def _to_prob_tensor(arr: Any, num_samples: int, num_aspects: int) -> Optional[np.ndarray]:
    if arr is None:
        return None
    probs = _to_numpy(arr).astype(np.float64)
    expected = (num_samples, num_aspects, 4)
    if probs.shape != expected:
        raise ValueError(f"y_prob must have shape {expected}, got {probs.shape}.")
    return probs


def _compute_3class_polarity_block(
    yt_flat: np.ndarray, yp_flat: np.ndarray
) -> Dict[str, Any]:
    """Compute 3-class polarity metrics over labels {1=Negative, 2=Neutral, 3=Positive}.

    If yp_flat contains 0 (missed aspect in end-to-end predictions), 0 counts as a false
    negative for the gold polarity class and as an incorrect prediction for accuracy,
    matching `sklearn.metrics.f1_score(..., labels=[1, 2, 3], zero_division=0)`.
    """
    total = int(yt_flat.size)
    if total == 0:
        empty_per_class = {
            ID_TO_LABEL[c]: {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "support": 0,
                "predicted": 0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
            }
            for c in POLARITY_IDS
        }
        return {
            "macro_f1": 0.0,
            "micro_f1": 0.0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "support": 0,
            "per_class": empty_per_class,
        }

    per_class: Dict[str, Dict[str, Any]] = {}
    f1s: List[float] = []
    sum_tp = 0
    sum_fp = 0
    sum_fn = 0

    for c in POLARITY_IDS:
        tp = int(np.sum((yt_flat == c) & (yp_flat == c)))
        fp = int(np.sum((yt_flat != c) & (yp_flat == c)))
        fn = int(np.sum((yt_flat == c) & (yp_flat != c)))
        p, r, f1 = _prf(tp, fp, fn)
        per_class[ID_TO_LABEL[c]] = {
            "precision": p,
            "recall": r,
            "f1": f1,
            "support": int(tp + fn),
            "predicted": int(tp + fp),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        f1s.append(f1)
        sum_tp += tp
        sum_fp += fp
        sum_fn += fn

    micro_p, micro_r, micro_f1 = _prf(sum_tp, sum_fp, sum_fn)
    accuracy = _safe_div(int(np.sum(yt_flat == yp_flat)), total)
    macro_f1 = float(np.mean(f1s))

    return {
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "accuracy": accuracy,
        "precision": micro_p,
        "recall": micro_r,
        "support": total,
        "per_class": per_class,
    }


def _compute_4class_macro_f1_1d(yt_col: np.ndarray, yp_col: np.ndarray) -> float:
    """Compute 4-class {0, 1, 2, 3} macro F1 for a single aspect column."""
    f1s: List[float] = []
    for c in ALL_CLASS_IDS:
        tp = int(np.sum((yt_col == c) & (yp_col == c)))
        fp = int(np.sum((yt_col != c) & (yp_col == c)))
        fn = int(np.sum((yt_col == c) & (yp_col != c)))
        _, _, f1 = _prf(tp, fp, fn)
        f1s.append(f1)
    return float(np.mean(f1s))


def compute_absa_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    aspects: Sequence[str] = ASPECTS,
    y_prob: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compute comprehensive Vietnamese ABSA evaluation metrics.

    Args:
        y_true: Ground-truth integer matrix of shape (N, num_aspects) in {0, 1, 2, 3}.
        y_pred: Predicted integer matrix of shape (N, num_aspects) in {0, 1, 2, 3}.
        aspects: Sequence of canonical aspect names matching column order.
        y_prob: Optional probability tensor of shape (N, num_aspects, 4). When supplied,
            an additional `polarity["oracle_given_gold_from_prob"]` block is computed using
            `argmax(y_prob[:, :, 1:4]) + 1` on gold-active pairs without altering the hard
            `(y_true, y_pred)` metrics.

    Returns:
        Structured dictionary with `summary`, `aspect_detection`, `polarity`, `joint_absa`,
        `per_aspect_joint`, and `confusion_matrix_4class`.
    """
    aspect_list = list(aspects)
    num_aspects = len(aspect_list)
    yt = _to_int_matrix(y_true, num_aspects, "y_true")
    yp = _to_int_matrix(y_pred, num_aspects, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(f"y_true shape {yt.shape} != y_pred shape {yp.shape}.")
    num_samples = int(yt.shape[0])
    probs = _to_prob_tensor(y_prob, num_samples, num_aspects)

    # 1. Aspect Detection (binary: y > 0 vs y == 0)
    yt_active = yt > 0
    yp_active = yp > 0

    ad_tp = int(np.sum(yt_active & yp_active))
    ad_fp = int(np.sum((~yt_active) & yp_active))
    ad_fn = int(np.sum(yt_active & (~yp_active)))
    ad_tn = int(np.sum((~yt_active) & (~yp_active)))
    ad_p, ad_r, ad_micro_f1 = _prf(ad_tp, ad_fp, ad_fn)
    ad_acc = _safe_div(ad_tp + ad_tn, num_samples * num_aspects)

    ad_per_aspect: Dict[str, Dict[str, Any]] = {}
    ad_f1_list: List[float] = []
    for idx, aspect in enumerate(aspect_list):
        tp_a = int(np.sum(yt_active[:, idx] & yp_active[:, idx]))
        fp_a = int(np.sum((~yt_active[:, idx]) & yp_active[:, idx]))
        fn_a = int(np.sum(yt_active[:, idx] & (~yp_active[:, idx])))
        tn_a = int(np.sum((~yt_active[:, idx]) & (~yp_active[:, idx])))
        p_a, r_a, f1_a = _prf(tp_a, fp_a, fn_a)
        ad_per_aspect[aspect] = {
            "precision": p_a,
            "recall": r_a,
            "f1": f1_a,
            "support": int(tp_a + fn_a),
            "predicted": int(tp_a + fp_a),
            "tp": tp_a,
            "fp": fp_a,
            "fn": fn_a,
            "tn": tn_a,
        }
        ad_f1_list.append(f1_a)

    ad_macro_f1 = float(np.mean(ad_f1_list)) if ad_f1_list else 0.0

    aspect_detection = {
        "micro_f1": ad_micro_f1,
        "macro_f1": ad_macro_f1,
        "precision": ad_p,
        "recall": ad_r,
        "accuracy": ad_acc,
        "tp": ad_tp,
        "fp": ad_fp,
        "fn": ad_fn,
        "tn": ad_tn,
        "support": int(ad_tp + ad_fn),
        "predicted": int(ad_tp + ad_fp),
        "per_aspect": ad_per_aspect,
    }

    # 2. Sentiment Polarity
    # 2a. Gold-active pairs (y_true > 0)
    gold_yt = yt[yt_active]
    gold_yp = yp[yt_active]
    given_gold_block = _compute_3class_polarity_block(gold_yt, gold_yp)
    missed_gold = int(np.sum(gold_yp == 0))
    given_gold_block["missed_gold_aspects"] = missed_gold
    given_gold_block["coverage"] = _safe_div(gold_yt.size - missed_gold, gold_yt.size)

    # 2b. End-to-end intersection pairs (y_true > 0 and y_pred > 0)
    inter_mask = yt_active & yp_active
    e2e_block = _compute_3class_polarity_block(yt[inter_mask], yp[inter_mask])

    polarity: Dict[str, Any] = {
        "macro_f1": given_gold_block["macro_f1"],
        "micro_f1": given_gold_block["micro_f1"],
        "accuracy": given_gold_block["accuracy"],
        "precision": given_gold_block["precision"],
        "recall": given_gold_block["recall"],
        "support": given_gold_block["support"],
        "per_class": given_gold_block["per_class"],
        "given_gold_aspect": given_gold_block,
        "end_to_end_polarity": e2e_block,
    }

    if probs is not None:
        oracle_pol_pred = np.argmax(probs[:, :, 1:4], axis=-1) + 1
        oracle_block = _compute_3class_polarity_block(yt[yt_active], oracle_pol_pred[yt_active])
        polarity["oracle_given_gold_from_prob"] = oracle_block

    # 3. Joint ABSA exact tuple (sample_idx, aspect, polarity) where label > 0
    joint_tp = int(np.sum(yt_active & (yt == yp)))
    joint_fp = int(np.sum(yp_active & (yt != yp)))
    joint_fn = int(np.sum(yt_active & (yt != yp)))
    joint_p, joint_r, joint_micro_f1 = _prf(joint_tp, joint_fp, joint_fn)

    per_aspect_joint: Dict[str, Dict[str, Any]] = {}
    joint_aspect_f1s: List[float] = []
    four_class_f1s: List[float] = []

    for idx, aspect in enumerate(aspect_list):
        yt_col = yt[:, idx]
        yp_col = yp[:, idx]
        tp_a = int(np.sum((yt_col > 0) & (yt_col == yp_col)))
        fp_a = int(np.sum((yp_col > 0) & (yt_col != yp_col)))
        fn_a = int(np.sum((yt_col > 0) & (yt_col != yp_col)))
        p_a, r_a, f1_a = _prf(tp_a, fp_a, fn_a)
        f1_4c = _compute_4class_macro_f1_1d(yt_col, yp_col)
        per_aspect_joint[aspect] = {
            "f1": f1_a,
            "precision": p_a,
            "recall": r_a,
            "support": int(tp_a + fn_a),
            "predicted": int(tp_a + fp_a),
            "tp": tp_a,
            "fp": fp_a,
            "fn": fn_a,
            "f1_4class_macro": f1_4c,
        }
        joint_aspect_f1s.append(f1_a)
        four_class_f1s.append(f1_4c)

    joint_macro_f1 = float(np.mean(joint_aspect_f1s)) if joint_aspect_f1s else 0.0
    macro_4class_f1 = float(np.mean(four_class_f1s)) if four_class_f1s else 0.0
    exact_match_ratio = (
        float(np.mean(np.all(yt == yp, axis=1))) if num_samples > 0 else 0.0
    )

    joint_absa = {
        "micro_f1": joint_micro_f1,
        "macro_f1": joint_macro_f1,
        "precision": joint_p,
        "recall": joint_r,
        "macro_4class_f1": macro_4class_f1,
        "exact_match_review_ratio": exact_match_ratio,
        "tp": joint_tp,
        "fp": joint_fp,
        "fn": joint_fn,
        "gold_tuples": int(joint_tp + joint_fn),
        "pred_tuples": int(joint_tp + joint_fp),
    }

    # 4. 4x4 Confusion Matrix across all (sample, aspect) cells
    cm = np.zeros((4, 4), dtype=np.int64)
    yt_all = yt.reshape(-1)
    yp_all = yp.reshape(-1)
    if yt_all.size > 0:
        np.add.at(cm, (yt_all, yp_all), 1)

    summary = {
        "ad_micro_f1": ad_micro_f1,
        "ad_macro_f1": ad_macro_f1,
        "ad_precision": ad_p,
        "ad_recall": ad_r,
        "polarity_macro_f1": polarity["macro_f1"],
        "polarity_micro_f1": polarity["micro_f1"],
        "polarity_accuracy": polarity["accuracy"],
        "polarity_e2e_macro_f1": e2e_block["macro_f1"],
        "polarity_e2e_accuracy": e2e_block["accuracy"],
        "joint_micro_f1": joint_micro_f1,
        "joint_macro_f1": joint_macro_f1,
        "joint_precision": joint_p,
        "joint_recall": joint_r,
        "macro_4class_f1": macro_4class_f1,
        "exact_match_review_ratio": exact_match_ratio,
        "num_samples": num_samples,
    }
    if probs is not None:
        summary["polarity_oracle_macro_f1"] = polarity["oracle_given_gold_from_prob"]["macro_f1"]
        summary["polarity_oracle_accuracy"] = polarity["oracle_given_gold_from_prob"]["accuracy"]

    return {
        "num_samples": num_samples,
        "num_aspects": num_aspects,
        "aspects": aspect_list,
        "summary": summary,
        "aspect_detection": aspect_detection,
        "polarity": polarity,
        "joint_absa": joint_absa,
        "per_aspect_joint": per_aspect_joint,
        "confusion_matrix_4class": cm.tolist(),
        "confusion_matrix_labels": list(ALL_CLASS_LABELS),
    }


def _exact_binomial_two_sided(k: int, n: int) -> float:
    """Two-sided exact binomial p-value for H0: p=0.5."""
    if n <= 0:
        return 1.0
    k_min = min(k, n - k)
    try:
        from scipy.stats import binomtest

        return float(binomtest(k_min, n, 0.5, alternative="two-sided").pvalue)
    except Exception:
        pass

    # Pure-Python log-space exact binomial sum for moderate n, normal fallback for huge n
    if n <= 2000:
        log_half_n = -n * math.log(2.0)
        log_fact_n = math.lgamma(n + 1)
        tail = 0.0
        for i in range(0, k_min + 1):
            log_p = log_fact_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
            tail += math.exp(log_p)
        return float(min(1.0, 2.0 * tail))

    z = (abs(n - 2 * k_min) - 1.0) / math.sqrt(n)
    return float(math.erfc(max(0.0, z) / math.sqrt(2.0)))


def _mcnemar_from_binary(correct_a: np.ndarray, correct_b: np.ndarray) -> Dict[str, Any]:
    ca = np.asarray(correct_a, dtype=bool).reshape(-1)
    cb = np.asarray(correct_b, dtype=bool).reshape(-1)
    if ca.shape != cb.shape:
        raise ValueError(f"Mismatched binary outcome shapes: {ca.shape} vs {cb.shape}.")

    n11 = int(np.sum(ca & cb))
    n10 = int(np.sum(ca & (~cb)))  # A right, B wrong
    n01 = int(np.sum((~ca) & cb))  # A wrong, B right
    n00 = int(np.sum((~ca) & (~cb)))
    discordant = n10 + n01

    if discordant == 0:
        statistic = 0.0
        chi2_p = 1.0
        exact_p = 1.0
        p_value = 1.0
    else:
        diff = abs(n01 - n10)
        statistic = float(((max(0.0, diff - 1.0)) ** 2) / discordant)
        chi2_p = float(math.erfc(math.sqrt(statistic / 2.0)))
        exact_p = _exact_binomial_two_sided(min(n01, n10), discordant)
        p_value = exact_p if discordant < 25 else chi2_p

    if n01 > n10:
        better = "model_b"
    elif n10 > n01:
        better = "model_a"
    else:
        better = "tie"

    total = int(ca.size)
    return {
        "n_items": total,
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "n11_both_correct": n11,
        "n10_a_only_correct": n10,
        "n01_b_only_correct": n01,
        "n00_both_wrong": n00,
        "discordant": discordant,
        "accuracy_a": _safe_div(n11 + n10, total),
        "accuracy_b": _safe_div(n11 + n01, total),
        "delta_b_minus_a": _safe_div(n01 - n10, total),
        "statistic": statistic,
        "chi2_p_value": chi2_p,
        "exact_p_value": exact_p,
        "p_value": p_value,
        "method": "exact_binomial" if discordant < 25 else "chi2_continuity_corrected",
        "significant_05": bool(p_value < 0.05),
        "significant_01": bool(p_value < 0.01),
        "significant_001": bool(p_value < 0.001),
        "better_model": better,
    }


def mcnemar_test(
    y_true: ArrayLike,
    y_pred_a: ArrayLike,
    y_pred_b: ArrayLike,
    level: str = "cell",
    active_only: bool = False,
) -> Dict[str, Any]:
    """Run paired McNemar's significance test comparing model A vs model B.

    Args:
        y_true: Ground-truth matrix (N, A).
        y_pred_a: Predictions from model A (N, A).
        y_pred_b: Predictions from model B (N, A).
        level: `"cell"` compares exact `(sample, aspect)` predictions (default),
            `"review"` compares exact full-review matches across all aspects.
        active_only: If True and `level == "cell"`, restrict comparison to cells
            where `y_true > 0 or y_pred_a > 0 or y_pred_b > 0` (active ABSA tuples).

    Returns:
        Dictionary with contingency counts (`n11`, `n10`, `n01`, `n00`), continuity-corrected
        chi-square statistic, `p_value`, `exact_p_value`, significance flags, plus nested
        `active_cell_level` and `review_level` breakdowns when `level == "cell"`.
    """
    yt = _to_numpy(y_true).astype(np.int64)
    ya = _to_numpy(y_pred_a).astype(np.int64)
    yb = _to_numpy(y_pred_b).astype(np.int64)
    if not (yt.shape == ya.shape == yb.shape) or yt.ndim != 2:
        raise ValueError(
            f"y_true, y_pred_a, y_pred_b must share 2D shape (N, A); "
            f"got {yt.shape}, {ya.shape}, {yb.shape}."
        )

    cell_ca = ya == yt
    cell_cb = yb == yt
    active_mask = (yt > 0) | (ya > 0) | (yb > 0)
    review_ca = np.all(cell_ca, axis=1)
    review_cb = np.all(cell_cb, axis=1)

    if level == "review":
        res = _mcnemar_from_binary(review_ca, review_cb)
        res["level"] = "review"
        return res

    if level != "cell":
        raise ValueError(f"Unsupported level={level!r}; expected 'cell' or 'review'.")

    if active_only:
        res = _mcnemar_from_binary(cell_ca[active_mask], cell_cb[active_mask])
        res["level"] = "active_cell"
        return res

    res = _mcnemar_from_binary(cell_ca, cell_cb)
    res["level"] = "cell"
    res["active_cell_level"] = _mcnemar_from_binary(
        cell_ca[active_mask], cell_cb[active_mask]
    )
    res["review_level"] = _mcnemar_from_binary(review_ca, review_cb)
    return res


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def save_predictions(
    model_name: str,
    split: str,
    ids: Sequence[int],
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_prob: Optional[Any] = None,
    inference_time_ms_per_sample: float = 0.0,
    extra: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    aspects: Sequence[str] = ASPECTS,
) -> Path:
    """Save model predictions in the unified project JSON schema.

    Schema:
        {
          "model_name": str,
          "split": str,
          "ids": [int],
          "y_true": [[10 ints]],
          "y_pred": [[10 ints]],
          "y_prob": [[[4 floats]*10]] | null,
          "inference_time_ms_per_sample": float,
          "extra": dict
        }
    """
    num_aspects = len(aspects)
    yt = _to_int_matrix(y_true, num_aspects, "y_true")
    yp = _to_int_matrix(y_pred, num_aspects, "y_pred")
    id_list = [int(i) for i in ids]
    if not (len(id_list) == yt.shape[0] == yp.shape[0]):
        raise ValueError(
            f"Length mismatch: len(ids)={len(id_list)}, y_true={yt.shape[0]}, y_pred={yp.shape[0]}."
        )

    probs_serialized: Optional[List[List[List[float]]]] = None
    if y_prob is not None:
        probs_arr = _to_prob_tensor(y_prob, yt.shape[0], num_aspects)
        assert probs_arr is not None
        probs_serialized = np.round(probs_arr, 6).tolist()

    target_dir = Path(output_dir) if output_dir is not None else Path(PREDICTIONS_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{model_name}_{split}.json"

    payload: Dict[str, Any] = {
        "model_name": str(model_name),
        "split": str(split),
        "ids": id_list,
        "y_true": yt.tolist(),
        "y_pred": yp.tolist(),
        "y_prob": probs_serialized,
        "inference_time_ms_per_sample": float(inference_time_ms_per_sample),
        "extra": extra if extra is not None else {},
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=None, default=_json_default)
    return out_path


def load_predictions(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a standardized prediction JSON file with UTF-8 encoding."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    required = {"model_name", "split", "ids", "y_true", "y_pred"}
    missing = required - set(data.keys())
    if missing:
        raise ValueError(f"Prediction file {p} missing required keys: {sorted(missing)}")
    return data


def save_metrics(
    model_name: str,
    split: str,
    metrics: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Save computed ABSA metrics JSON to `outputs/metrics/<model_name>_<split>_metrics.json`."""
    target_dir = Path(output_dir) if output_dir is not None else Path(METRICS_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{model_name}_{split}_metrics.json"

    payload: Dict[str, Any] = {
        "model_name": str(model_name),
        "split": str(split),
        "metrics": metrics,
        "extra": extra if extra is not None else {},
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=_json_default)
    return out_path


def format_metrics_summary(metrics: Dict[str, Any], model_name: Optional[str] = None) -> str:
    """Return a concise multi-line summary of key ABSA metrics for console logging."""
    s = metrics["summary"]
    header = f"[{model_name}] " if model_name else ""
    return (
        f"{header}N={s['num_samples']} | "
        f"AD Micro/Macro F1={s['ad_micro_f1']*100:.2f}%/{s['ad_macro_f1']*100:.2f}% | "
        f"Pol(Gold) Macro-F1/Acc={s['polarity_macro_f1']*100:.2f}%/{s['polarity_accuracy']*100:.2f}% | "
        f"Pol(E2E) Macro-F1={s['polarity_e2e_macro_f1']*100:.2f}% | "
        f"Joint Micro/Macro F1={s['joint_micro_f1']*100:.2f}%/{s['joint_macro_f1']*100:.2f}% | "
        f"4-Class Macro-F1={s['macro_4class_f1']*100:.2f}% | "
        f"ExactReview={s['exact_match_review_ratio']*100:.2f}%"
    )
