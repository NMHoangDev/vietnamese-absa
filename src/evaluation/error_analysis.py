"""Automated pure-NLP linguistic error slicing and error taxonomy analysis for Vietnamese ABSA.

Slices UIT-ViSFD evaluation splits across Vietnamese linguistic phenomena:
- Contrasting clauses (`nhưng`, `tuy nhiên`, `tuy`, `nhưng mà`, `cơ mà`, `mà`, ...)
- Contrasting clauses with mixed gold polarity (Pos + Neg in the same review)
- Negation markers (`không`, `chưa`, `chẳng`, `đừng`, `chả`, `ko`, ...)
- High multi-aspect density (`>= 3` mentioned aspects per review)
- Teencode / slang / elongated-character heavy reviews
- Rare aspects (`STORAGE`, `SER&ACC`) vs Frequent aspects (`GENERAL`, `BATTERY`)
- Short (`<= 10` tokens) vs Medium (`11-30`) vs Long (`> 30` tokens) reviews

Produces `outputs/metrics/error_analysis.json` consumed by `visualizations.py`,
`app/streamlit_app.py` (Tab 4), and `REPORT.md`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.evaluation.metrics import (
    ASPECTS,
    ID_TO_LABEL,
    compute_absa_metrics,
)

try:
    from src.config import METRICS_DIR
except Exception:
    METRICS_DIR = Path(__file__).resolve().parents[2] / "outputs" / "metrics"


# Vietnamese pure-NLP linguistic marker patterns (Unicode-aware word boundaries)
CONTRAST_PATTERN = re.compile(
    r"(?<!\w)(?:nhưng\s+mà|tuy\s+nhiên|cơ\s+mà|tuy\s+vậy|tuy\s+thế|mặc\s+dù|dù\s+vậy|"
    r"nhưng_mà|tuy_nhiên|cơ_mà|tuy_vậy|mặc_dù|nhưng|tuy|mà|song)(?!\w)",
    flags=re.IGNORECASE | re.UNICODE,
)

NEGATION_PATTERN = re.compile(
    r"(?<!\w)(?:không|chưa|chẳng|đừng|chả|ko|kh|hk|hok|hem|hông|kg|k)(?!\w)",
    flags=re.IGNORECASE | re.UNICODE,
)

TEENCODE_TOKENS = {
    "ko", "k", "kh", "hk", "hok", "hem", "kg", "dc", "đc", "đk", "dk",
    "sp", "đt", "dt", "nv", "tgdd", "fpt", "bt", "bth", "bthg",
    "ok", "oke", "okela", "okie", "oki", "mik", "mk", "mh", "m",
    "j", "z", "vs", "cx", "r", "rùi", "rui", "nhìu", "nhiu", "nh",
    "wa", "wá", "lun", "luon", "nx", "nua", "đag", "dag", "tks", "tk",
    "mn", "ntn", "vl", "vcl", "ck", "vk", "ib", "ad", "qc", "fb", "zl",
    "ms", "mng", "bik", "bit", "bít", "h", "bh", "trc", "sau", "t",
    "ng", "ngta", "nta", "đẹp", "xài", "sài", "lag", "giật", "trâu",
    "cùi", "phế", "mượt", "ổn", "đỉnh", "ngon", "hơi", "quá",
}
# Strict slang/teencode subset (excluding standard Vietnamese words like đẹp/ổn/quá)
STRICT_TEENCODE_TOKENS = {
    "ko", "k", "kh", "hk", "hok", "hem", "hông", "kg",
    "dc", "đc", "đk", "dk", "sp", "đt", "dt", "nv", "tgdd",
    "bt", "bth", "bthg", "ok", "oke", "okela", "okie", "oki",
    "mik", "mk", "mh", "j", "z", "vs", "cx", "r", "rùi", "rui",
    "nhìu", "nhiu", "wa", "wá", "lun", "nx", "đag", "dag",
    "tks", "tk", "mn", "ntn", "vl", "vcl", "ib", "ad", "ms",
    "mng", "bik", "bit", "bít", "bh", "trc", "ngta", "nta",
    "sz", "rep", "ship", "feedback", "fullbox", "seal", "pin",
    "cam", "màn", "ram", "rom", "app", "game", "lag", "wifi", "4g", "5g",
}
PURE_TEENCODE_SLANG = {
    "ko", "k", "kh", "hk", "hok", "hem", "hông", "kg",
    "dc", "đc", "đk", "dk", "sp", "đt", "dt", "nv", "tgdd",
    "bt", "bth", "bthg", "oke", "okela", "okie", "oki", "ok",
    "mik", "mk", "mh", "j", "z", "vs", "cx", "r", "rùi", "rui",
    "nhìu", "nhiu", "wa", "wá", "lun", "nx", "đag", "dag",
    "tks", "tk", "mn", "ntn", "vl", "vcl", "mng", "bik", "bit", "bít",
    "bh", "trc", "ngta", "nta", "cg", "cũg", "đag", "đb", "đg",
    "đx", "e", "a", "ae", "b", "c", "d", "g", "h", "m", "n", "t", "v",
    "sao", "zậy", "vậy", "thui", "dth", "dthg", "kute", "cute",
    "ck", "vk", "uk", "uh", "uhm", "ừm", "tạm", "cùi", "phế", "trâu",
}
# Focused teencode lexicon (avoiding single-letter false positives unless truly standalone slang)
TEENCODE_LEXICON = {
    "ko", "k", "kh", "hk", "hok", "hem", "hông", "kg",
    "dc", "đc", "đk", "dk", "sp", "đt", "dt", "nv", "tgdd",
    "bt", "bth", "bthg", "ok", "oke", "okela", "okie", "oki",
    "mik", "mk", "mh", "j", "vs", "cx", "rùi", "rui",
    "nhìu", "nhiu", "wa", "wá", "lun", "nx", "đag", "dag",
    "tks", "tk", "mn", "ntn", "vl", "vcl", "mng", "bik", "bit", "bít",
    "bh", "trc", "ngta", "nta", "cũg", "cg", "thui", "zậy",
    "ae", "r", "m", "t", "v", "z", "đx", "uk", "uh", "uhm",
    "sài", "lag", "trâu", "cùi", "phế", "full", "ship", "rep",
}

ELONGATED_PATTERN = re.compile(r"([a-zà-ỹ])\1{2,}", flags=re.IGNORECASE | re.UNICODE)
WORD_TOKEN_PATTERN = re.compile(r"[0-9a-zà-ỹ_]+", flags=re.IGNORECASE | re.UNICODE)

RARE_ASPECTS = ("STORAGE", "SER&ACC")
FREQUENT_ASPECTS = ("GENERAL", "BATTERY")

SLICE_LABELS_VI: Dict[str, str] = {
    "all": "Toàn bộ tập Test",
    "contrasting_clauses": "Mệnh đề tương phản (nhưng/tuy nhiên/mà)",
    "contrasting_mixed_polarity": "Tương phản + Cảm xúc trái chiều (Pos & Neg)",
    "negation": "Phủ định (không/chưa/chẳng/ko)",
    "multi_aspect_high": "Đa khía cạnh dày đặc (>= 3 khía cạnh)",
    "single_aspect": "Đơn khía cạnh (1 khía cạnh)",
    "teencode_heavy": "Teencode / Tiếng lóng / Kéo dài ký tự",
    "rare_aspects": "Khía cạnh hiếm (STORAGE, SER&ACC)",
    "frequent_aspects": "Khía cạnh phổ biến (GENERAL, BATTERY)",
    "short_reviews": "Đánh giá ngắn (<= 22 từ)",
    "medium_reviews": "Đánh giá trung bình (23–44 từ)",
    "long_reviews": "Đánh giá dài (> 44 từ)",
}


def load_jsonl_dataset(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load processed JSONL dataset split with strict UTF-8 encoding."""
    records: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _extract_tokens(text: str) -> List[str]:
    return WORD_TOKEN_PATTERN.findall(text.lower())


def detect_linguistic_features(record: Dict[str, Any]) -> Dict[str, Any]:
    """Extract pure-NLP linguistic phenomena flags and counts for one review."""
    raw_text = str(record.get("text", "") or "")
    norm_text = str(record.get("text_norm", raw_text) or raw_text)
    seg_text = str(record.get("text_segmented", norm_text) or norm_text)
    label_vec = record.get("label_vector") or [0] * len(ASPECTS)

    contrast_hits = CONTRAST_PATTERN.findall(raw_text) + CONTRAST_PATTERN.findall(norm_text)
    has_contrast = len(contrast_hits) > 0

    negation_hits = NEGATION_PATTERN.findall(raw_text) + NEGATION_PATTERN.findall(norm_text)
    has_negation = len(negation_hits) > 0

    raw_tokens = _extract_tokens(raw_text)
    norm_tokens = _extract_tokens(norm_text)
    teencode_hits = [tok for tok in raw_tokens if tok in TEENCODE_LEXICON]
    elongated_hits = ELONGATED_PATTERN.findall(raw_text)

    # Lexical normalization diff: tokens changed by teencode normalization
    raw_set = set(raw_tokens)
    norm_set = set(norm_tokens)
    norm_changed_count = len(raw_set - norm_set)

    # Teencode-heavy criterion: >= 2 slang/elongated hits OR (>=1 hit + normalization changed tokens)
    teencode_score = len(teencode_hits) + len(elongated_hits)
    is_teencode_heavy = (teencode_score >= 2) or (
        len(teencode_hits) >= 1 and norm_changed_count >= 1
    ) or (len(elongated_hits) >= 1)

    active_aspects = [ASPECTS[i] for i, v in enumerate(label_vec) if int(v) > 0]
    active_polarities = {int(v) for v in label_vec if int(v) > 0}
    n_aspects = len(active_aspects)
    has_mixed_polarity = (1 in active_polarities) and (3 in active_polarities)

    has_rare = any(a in active_aspects for a in RARE_ASPECTS)
    has_frequent = any(a in active_aspects for a in FREQUENT_ASPECTS)

    word_len = len(norm_tokens) if norm_tokens else len(raw_tokens)

    slices: List[str] = []
    if has_contrast:
        slices.append("contrasting_clauses")
    if has_contrast and has_mixed_polarity:
        slices.append("contrasting_mixed_polarity")
    if has_negation:
        slices.append("negation")
    if n_aspects >= 3:
        slices.append("multi_aspect_high")
    elif n_aspects == 1:
        slices.append("single_aspect")
    if is_teencode_heavy:
        slices.append("teencode_heavy")
    if has_rare:
        slices.append("rare_aspects")
    if has_frequent:
        slices.append("frequent_aspects")
    if word_len <= 22:
        slices.append("short_reviews")
    elif word_len <= 44:
        slices.append("medium_reviews")
    else:
        slices.append("long_reviews")

    return {
        "word_len": word_len,
        "num_active_aspects": n_aspects,
        "has_contrast": has_contrast,
        "contrast_markers": sorted({h.lower() for h in contrast_hits}),
        "has_negation": has_negation,
        "negation_markers": sorted({h.lower() for h in negation_hits}),
        "teencode_hits": sorted(set(teencode_hits)),
        "elongated_count": len(elongated_hits),
        "is_teencode_heavy": is_teencode_heavy,
        "has_mixed_polarity": has_mixed_polarity,
        "has_rare_aspect": has_rare,
        "has_frequent_aspect": has_frequent,
        "slices": slices,
        "seg_token_count": len(seg_text.split()),
    }


def _align_predictions_to_records(
    records: List[Dict[str, Any]],
    pred_payload: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Align prediction rows to dataset records by `id` (fallback to positional order)."""
    ids = pred_payload.get("ids")
    yt = np.asarray(pred_payload["y_true"], dtype=np.int64)
    yp = np.asarray(pred_payload["y_pred"], dtype=np.int64)

    if ids is not None and len(ids) == len(records):
        rec_ids = [int(r["id"]) for r in records]
        pred_ids = [int(i) for i in ids]
        if rec_ids == pred_ids:
            return yt, yp
        id_to_idx = {pid: idx for idx, pid in enumerate(pred_ids)}
        if all(rid in id_to_idx for rid in rec_ids):
            order = [id_to_idx[rid] for rid in rec_ids]
            return yt[order], yp[order]

    if len(yt) != len(records):
        raise ValueError(
            f"Sample count mismatch for {pred_payload.get('model_name')}: "
            f"records={len(records)} vs predictions={len(yt)}."
        )
    return yt, yp


def compute_error_taxonomy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    aspects: Sequence[str] = ASPECTS,
) -> Dict[str, Any]:
    """Decompose all (sample, aspect) errors into fine-grained ABSA failure modes."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)

    fn_aspect = int(np.sum((yt > 0) & (yp == 0)))
    fp_aspect = int(np.sum((yt == 0) & (yp > 0)))
    pos_to_neg = int(np.sum((yt == 3) & (yp == 1)))
    neg_to_pos = int(np.sum((yt == 1) & (yp == 3)))
    neutral_to_polar = int(np.sum((yt == 2) & ((yp == 1) | (yp == 3))))
    polar_to_neutral = int(np.sum(((yt == 1) | (yt == 3)) & (yp == 2)))

    polarity_flip = pos_to_neg + neg_to_pos
    neutral_confusion = neutral_to_polar + polar_to_neutral
    total_errors = fn_aspect + fp_aspect + polarity_flip + neutral_confusion

    def _share(count: int) -> float:
        return float(count / total_errors) if total_errors > 0 else 0.0

    per_aspect_errors: Dict[str, Dict[str, int]] = {}
    for idx, aspect in enumerate(aspects):
        yt_c = yt[:, idx]
        yp_c = yp[:, idx]
        per_aspect_errors[aspect] = {
            "fn_aspect": int(np.sum((yt_c > 0) & (yp_c == 0))),
            "fp_aspect": int(np.sum((yt_c == 0) & (yp_c > 0))),
            "polarity_flip": int(
                np.sum(((yt_c == 3) & (yp_c == 1)) | ((yt_c == 1) & (yp_c == 3)))
            ),
            "neutral_confusion": int(
                np.sum(
                    ((yt_c == 2) & ((yp_c == 1) | (yp_c == 3)))
                    | (((yt_c == 1) | (yt_c == 3)) & (yp_c == 2))
                )
            ),
        }

    return {
        "total_cell_errors": total_errors,
        "counts": {
            "false_negative_aspect": fn_aspect,
            "false_positive_aspect": fp_aspect,
            "polarity_flip_pos_neg": polarity_flip,
            "pos_predicted_as_neg": pos_to_neg,
            "neg_predicted_as_pos": neg_to_pos,
            "neutral_confusion": neutral_confusion,
            "neutral_predicted_as_polar": neutral_to_polar,
            "polar_predicted_as_neutral": polar_to_neutral,
        },
        "shares": {
            "false_negative_aspect": _share(fn_aspect),
            "false_positive_aspect": _share(fp_aspect),
            "polarity_flip_pos_neg": _share(polarity_flip),
            "neutral_confusion": _share(neutral_confusion),
        },
        "per_aspect": per_aspect_errors,
    }


def _vec_to_active_dict(vec: Sequence[int], aspects: Sequence[str] = ASPECTS) -> Dict[str, str]:
    return {
        aspects[i]: ID_TO_LABEL[int(vec[i])]
        for i in range(len(aspects))
        if int(vec[i]) > 0
    }


def _describe_sample_errors(
    yt_row: np.ndarray, yp_row: np.ndarray, aspects: Sequence[str] = ASPECTS
) -> Tuple[List[str], List[str]]:
    """Return human-readable error strings and canonical error tags for one review."""
    descriptions: List[str] = []
    tags: List[str] = []
    for idx, aspect in enumerate(aspects):
        t = int(yt_row[idx])
        p = int(yp_row[idx])
        if t == p:
            continue
        if t > 0 and p == 0:
            descriptions.append(f"Miss {aspect} (Gold={ID_TO_LABEL[t]}, Pred=None)")
            tags.append("false_negative_aspect")
        elif t == 0 and p > 0:
            descriptions.append(f"Hallucinate {aspect} (Gold=None, Pred={ID_TO_LABEL[p]})")
            tags.append("false_positive_aspect")
        elif (t == 3 and p == 1) or (t == 1 and p == 3):
            descriptions.append(
                f"PolarityFlip {aspect} (Gold={ID_TO_LABEL[t]}, Pred={ID_TO_LABEL[p]})"
            )
            tags.append("polarity_flip_pos_neg")
        else:
            descriptions.append(
                f"NeutralConf {aspect} (Gold={ID_TO_LABEL[t]}, Pred={ID_TO_LABEL[p]})"
            )
            tags.append("neutral_confusion")
    return descriptions, sorted(set(tags))


def _pick_tier_representatives(
    model_names: List[str],
    overall_joint_f1: Dict[str, float],
) -> Dict[str, Optional[str]]:
    """Identify representative Tier 1 (Classical), Tier 2 (BiLSTM), Tier 3 (Transformer) models."""
    tier1 = [m for m in model_names if m.startswith(("classical", "svm", "logreg", "tfidf"))]
    tier2 = [m for m in model_names if "bilstm" in m or "lstm" in m]
    tier3 = [m for m in model_names if any(k in m for k in ("phobert", "vit5", "xlmr", "transformer"))]

    def _best(cands: List[str]) -> Optional[str]:
        if not cands:
            return None
        return max(cands, key=lambda m: overall_joint_f1.get(m, -1.0))

    return {
        "tier1_classical": _best(tier1),
        "tier2_bilstm": _best(tier2),
        "tier3_transformer": _best(tier3),
    }


def _aspect_group_metrics(
    yt: np.ndarray, yp: np.ndarray, target_aspects: Sequence[str]
) -> Dict[str, Any]:
    """Compute micro & macro Joint F1 and AD F1 restricted strictly to a subset of aspects."""
    idxs = [ASPECTS.index(a) for a in target_aspects if a in ASPECTS]
    if not idxs:
        return {}
    sub_metrics = compute_absa_metrics(
        yt[:, idxs], yp[:, idxs], aspects=[ASPECTS[i] for i in idxs]
    )
    return {
        "aspects": [ASPECTS[i] for i in idxs],
        "ad_micro_f1": sub_metrics["aspect_detection"]["micro_f1"],
        "ad_macro_f1": sub_metrics["aspect_detection"]["macro_f1"],
        "joint_micro_f1": sub_metrics["joint_absa"]["micro_f1"],
        "joint_macro_f1": sub_metrics["joint_absa"]["macro_f1"],
        "polarity_macro_f1": sub_metrics["polarity"]["macro_f1"],
        "support": sub_metrics["joint_absa"]["gold_tuples"],
        "per_aspect_joint": sub_metrics["per_aspect_joint"],
    }


def run_error_analysis(
    records: List[Dict[str, Any]],
    predictions_by_model: Dict[str, Dict[str, Any]],
    output_path: Optional[Union[str, Path]] = None,
    max_examples_per_bucket: int = 15,
) -> Dict[str, Any]:
    """Run full pure-NLP linguistic error slicing and comparative failure analysis.

    Args:
        records: List of dataset records from `data/processed/test.jsonl`.
        predictions_by_model: Mapping `model_name -> prediction_payload` loaded from
            `outputs/predictions/<model>_test.json`.
        output_path: Optional JSON output path (defaults to `outputs/metrics/error_analysis.json`).
        max_examples_per_bucket: Maximum concrete misclassified reviews per category.

    Returns:
        Full error analysis report dictionary.
    """
    if not records:
        raise ValueError("Dataset records list is empty.")
    if not predictions_by_model:
        raise ValueError("predictions_by_model is empty.")

    n_samples = len(records)
    gold_matrix = np.asarray([r["label_vector"] for r in records], dtype=np.int64)
    ling_features = [detect_linguistic_features(r) for r in records]

    # Build slice index masks
    slice_names = [
        "all",
        "contrasting_clauses",
        "contrasting_mixed_polarity",
        "negation",
        "multi_aspect_high",
        "single_aspect",
        "teencode_heavy",
        "rare_aspects",
        "frequent_aspects",
        "short_reviews",
        "medium_reviews",
        "long_reviews",
    ]
    slice_indices: Dict[str, np.ndarray] = {"all": np.arange(n_samples, dtype=np.int64)}
    for sname in slice_names[1:]:
        idxs = [i for i, feat in enumerate(ling_features) if sname in feat["slices"]]
        slice_indices[sname] = np.asarray(idxs, dtype=np.int64)

    slice_stats: Dict[str, Dict[str, Any]] = {}
    for sname, idxs in slice_indices.items():
        slice_stats[sname] = {
            "label_vi": SLICE_LABELS_VI.get(sname, sname),
            "count": int(idxs.size),
            "ratio": float(idxs.size / n_samples),
            "avg_aspects_per_review": (
                float(np.mean(np.sum(gold_matrix[idxs] > 0, axis=1)))
                if idxs.size > 0
                else 0.0
            ),
            "avg_word_len": (
                float(np.mean([ling_features[i]["word_len"] for i in idxs]))
                if idxs.size > 0
                else 0.0
            ),
        }

    # Align predictions per model
    aligned_preds: Dict[str, np.ndarray] = {}
    overall_joint_f1: Dict[str, float] = {}
    slice_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {sname: {} for sname in slice_names}
    error_taxonomy: Dict[str, Dict[str, Any]] = {}
    confusion_matrices: Dict[str, List[List[int]]] = {}
    rare_vs_frequent: Dict[str, Dict[str, Any]] = {}

    for model_name, payload in sorted(predictions_by_model.items()):
        yt, yp = _align_predictions_to_records(records, payload)
        if not np.array_equal(yt, gold_matrix):
            # Trust aligned y_true if dataset order differed slightly, otherwise flag discrepancy
            yt_use = yt
        else:
            yt_use = gold_matrix
        aligned_preds[model_name] = yp

        full_m = compute_absa_metrics(yt_use, yp, aspects=ASPECTS)
        overall_joint_f1[model_name] = full_m["joint_absa"]["micro_f1"]
        confusion_matrices[model_name] = full_m["confusion_matrix_4class"]
        error_taxonomy[model_name] = compute_error_taxonomy(yt_use, yp, aspects=ASPECTS)
        rare_vs_frequent[model_name] = {
            "rare": _aspect_group_metrics(yt_use, yp, RARE_ASPECTS),
            "frequent": _aspect_group_metrics(yt_use, yp, FREQUENT_ASPECTS),
        }

        for sname, idxs in slice_indices.items():
            if idxs.size == 0:
                slice_metrics[sname][model_name] = {
                    "count": 0,
                    "ad_micro_f1": 0.0,
                    "ad_macro_f1": 0.0,
                    "polarity_macro_f1": 0.0,
                    "polarity_e2e_macro_f1": 0.0,
                    "joint_micro_f1": 0.0,
                    "joint_macro_f1": 0.0,
                    "exact_match_review_ratio": 0.0,
                }
                continue
            sm = compute_absa_metrics(yt_use[idxs], yp[idxs], aspects=ASPECTS)
            slice_metrics[sname][model_name] = {
                "count": int(idxs.size),
                "ad_micro_f1": sm["aspect_detection"]["micro_f1"],
                "ad_macro_f1": sm["aspect_detection"]["macro_f1"],
                "polarity_macro_f1": sm["polarity"]["macro_f1"],
                "polarity_e2e_macro_f1": sm["polarity"]["end_to_end_polarity"]["macro_f1"],
                "joint_micro_f1": sm["joint_absa"]["micro_f1"],
                "joint_macro_f1": sm["joint_absa"]["macro_f1"],
                "exact_match_review_ratio": sm["joint_absa"]["exact_match_review_ratio"],
            }

    model_names = sorted(aligned_preds.keys())
    tier_reps = _pick_tier_representatives(model_names, overall_joint_f1)
    best_model = max(model_names, key=lambda m: overall_joint_f1[m])

    # Build rich concrete review examples for qualitative analysis & Tab 4 UI explorer
    def _build_example(idx: int) -> Dict[str, Any]:
        rec = records[idx]
        feat = ling_features[idx]
        yt_row = gold_matrix[idx]
        preds_dict: Dict[str, Dict[str, str]] = {}
        errs_dict: Dict[str, List[str]] = {}
        err_tags_all: set[str] = set()
        err_counts: Dict[str, int] = {}

        for m in model_names:
            yp_row = aligned_preds[m][idx]
            preds_dict[m] = _vec_to_active_dict(yp_row)
            descs, tags = _describe_sample_errors(yt_row, yp_row)
            errs_dict[m] = descs
            err_counts[m] = len(descs)
            err_tags_all.update(tags)

        return {
            "id": int(rec["id"]),
            "text": str(rec.get("text", "")),
            "text_norm": str(rec.get("text_norm", "")),
            "n_stars": rec.get("n_stars"),
            "word_len": feat["word_len"],
            "slices": feat["slices"],
            "contrast_markers": feat["contrast_markers"],
            "negation_markers": feat["negation_markers"],
            "teencode_hits": feat["teencode_hits"],
            "gold": _vec_to_active_dict(yt_row),
            "predictions": preds_dict,
            "model_errors": errs_dict,
            "error_counts": err_counts,
            "error_tags": sorted(err_tags_all),
        }

    # Categorize interesting examples
    all_error_examples: List[Dict[str, Any]] = []
    tier3_wins: List[Dict[str, Any]] = []
    tier2_wins_over_tier1: List[Dict[str, Any]] = []
    hard_all_tiers_wrong: List[Dict[str, Any]] = []
    by_slice_examples: Dict[str, List[Dict[str, Any]]] = {
        s: []
        for s in (
            "contrasting_clauses",
            "contrasting_mixed_polarity",
            "negation",
            "multi_aspect_high",
            "teencode_heavy",
            "rare_aspects",
            "polarity_flip_pos_neg",
            "neutral_confusion",
        )
    }

    t1 = tier_reps["tier1_classical"]
    t2 = tier_reps["tier2_bilstm"]
    t3 = tier_reps["tier3_transformer"]
    active_tiers = [m for m in (t1, t2, t3) if m is not None]

    # Score samples by error severity & linguistic richness so top examples are insightful
    candidate_rows: List[Tuple[int, int, int]] = []
    for i in range(n_samples):
        best_errs = int(np.sum(aligned_preds[best_model][i] != gold_matrix[i]))
        total_tier_errs = sum(
            int(np.sum(aligned_preds[m][i] != gold_matrix[i])) for m in active_tiers
        )
        if total_tier_errs > 0:
            candidate_rows.append((i, best_errs, total_tier_errs))

    # Sort primarily by total errors across tiers and linguistic density
    candidate_rows.sort(
        key=lambda x: (
            x[1] > 0,
            len(ling_features[x[0]]["slices"]),
            x[2],
            -abs(ling_features[x[0]]["word_len"] - 22),
        ),
        reverse=True,
    )

    for i, best_errs, _ in candidate_rows:
        ex = _build_example(i)
        if len(all_error_examples) < 120:
            all_error_examples.append(ex)

        # Tier progression showcases
        if t3 and t1 and ex["error_counts"][t3] == 0 and ex["error_counts"][t1] > 0:
            if len(tier3_wins) < max_examples_per_bucket:
                tier3_wins.append(ex)
        if t2 and t1 and ex["error_counts"][t2] == 0 and ex["error_counts"][t1] > 0:
            if len(tier2_wins_over_tier1) < max_examples_per_bucket:
                tier2_wins_over_tier1.append(ex)
        if active_tiers and all(ex["error_counts"][m] > 0 for m in active_tiers):
            if len(hard_all_tiers_wrong) < max_examples_per_bucket:
                hard_all_tiers_wrong.append(ex)

        # Populate per-slice & per-error-tag examples (prefer cases where best model or multiple tiers err)
        for sname in (
            "contrasting_clauses",
            "contrasting_mixed_polarity",
            "negation",
            "multi_aspect_high",
            "teencode_heavy",
            "rare_aspects",
        ):
            if (
                sname in ex["slices"]
                and len(by_slice_examples[sname]) < max_examples_per_bucket
            ):
                by_slice_examples[sname].append(ex)

        for tag in ("polarity_flip_pos_neg", "neutral_confusion"):
            if tag in ex["error_tags"] and len(by_slice_examples[tag]) < max_examples_per_bucket:
                by_slice_examples[tag].append(ex)

    report: Dict[str, Any] = {
        "num_test_samples": n_samples,
        "models": model_names,
        "best_model": best_model,
        "tier_representatives": tier_reps,
        "slice_labels_vi": SLICE_LABELS_VI,
        "slice_stats": slice_stats,
        "slice_metrics": slice_metrics,
        "rare_vs_frequent_aspects": rare_vs_frequent,
        "error_taxonomy": error_taxonomy,
        "confusion_matrices_4class": confusion_matrices,
        "confusion_matrix_labels": ["None", "Negative", "Neutral", "Positive"],
        "tier_comparison_examples": {
            "hard_all_tiers_wrong": hard_all_tiers_wrong,
            "tier3_wins_over_tier1": tier3_wins,
            "tier2_wins_over_tier1": tier2_wins_over_tier1,
        },
        "examples_by_slice": by_slice_examples,
        "misclassified_examples": all_error_examples,
    }

    target_path = (
        Path(output_path)
        if output_path is not None
        else Path(METRICS_DIR) / "error_analysis.json"
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report
