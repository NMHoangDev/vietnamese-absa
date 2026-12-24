"""Train, tune, evaluate, and ablate Tier-1 Classical Pure-NLP ABSA models on UIT-ViSFD.

Produces:
- Checkpoints:
  - ``outputs/models/classical_svm/`` (2-Stage Calibrated LinearSVC + Dev Threshold Tuning)
  - ``outputs/models/classical_logreg/`` (2-Stage Logistic Regression + Dev C & Threshold Tuning)
- Predictions (dev & test, uniform JSON schema via ``src.evaluation.metrics.save_predictions``):
  - ``outputs/predictions/classical_svm_{dev,test}.json``
  - ``outputs/predictions/classical_logreg_{dev,test}.json``
- Metrics & 5-Step Pure-NLP Ablation Study:
  - ``outputs/metrics/classical_svm_metrics.json``
  - ``outputs/metrics/classical_logreg_metrics.json``
  - ``outputs/metrics/classical_ablation.json``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure project root is importable when invoked as `python scripts/train_classical.py`
PROJECT_ROOT_DEFAULT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DEFAULT))

try:
    from src.config import (
        ASPECTS,
        DATA_PROCESSED_DIR,
        METRICS_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        PREDICTIONS_DIR,
        SEED,
    )
except ImportError:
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
    DATA_PROCESSED_DIR = PROJECT_ROOT_DEFAULT / "data" / "processed"
    OUTPUTS_DIR = PROJECT_ROOT_DEFAULT / "outputs"
    MODELS_DIR = OUTPUTS_DIR / "models"
    PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
    METRICS_DIR = OUTPUTS_DIR / "metrics"
    SEED = 42

from src.evaluation.metrics import (
    compute_absa_metrics,
    format_metrics_summary,
    save_metrics,
    save_predictions,
)
from src.models.classical.model import ClassicalABSAModel


def _configure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def load_jsonl_split(path: Path) -> Dict[str, Any]:
    """Load a processed UIT-ViSFD JSONL split into structured lists & label matrix."""
    if not path.exists():
        raise FileNotFoundError(f"Processed dataset split not found: {path}")

    ids: List[int] = []
    texts_raw: List[str] = []
    texts_norm: List[str] = []
    texts_seg: List[str] = []
    labels: List[List[int]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ids.append(int(rec.get("id", line_idx)))
            raw = str(rec.get("text", ""))
            norm = str(rec.get("text_norm", raw))
            seg = str(rec.get("text_segmented", norm))
            texts_raw.append(raw)
            texts_norm.append(norm)
            texts_seg.append(seg)
            labels.append([int(v) for v in rec["label_vector"]])

    return {
        "ids": ids,
        "text": texts_raw,
        "text_norm": texts_norm,
        "text_segmented": texts_seg,
        "y": np.asarray(labels, dtype=np.int64),
    }


def _extract_summary_scores(metrics: Dict[str, Any]) -> Dict[str, float]:
    """Extract key scalar metrics cleanly from ``compute_absa_metrics`` output."""
    s = metrics.get("summary", {})
    out = {
        "ad_micro_f1": round(float(s.get("ad_micro_f1", 0.0)), 4),
        "ad_macro_f1": round(float(s.get("ad_macro_f1", 0.0)), 4),
        "polarity_macro_f1": round(float(s.get("polarity_macro_f1", 0.0)), 4),
        "polarity_accuracy": round(float(s.get("polarity_accuracy", 0.0)), 4),
        "polarity_e2e_macro_f1": round(float(s.get("polarity_e2e_macro_f1", 0.0)), 4),
        "joint_micro_f1": round(float(s.get("joint_micro_f1", 0.0)), 4),
        "joint_macro_f1": round(float(s.get("joint_macro_f1", 0.0)), 4),
        "macro_4class_f1": round(float(s.get("macro_4class_f1", 0.0)), 4),
        "exact_match_review_ratio": round(float(s.get("exact_match_review_ratio", 0.0)), 4),
    }
    if "polarity_oracle_macro_f1" in s:
        out["polarity_oracle_macro_f1"] = round(float(s["polarity_oracle_macro_f1"]), 4)
    return out


def measure_inference(
    model: ClassicalABSAModel,
    texts: Sequence[str],
    n_warmup: int = 1,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run end-to-end prediction (vectorize + predict) and measure ms/sample latency."""
    if len(texts) == 0:
        y_pred, y_prob = model.predict(texts)
        return y_pred, y_prob, 0.0

    # Warm-up pass on a small slice to stabilize caches
    for _ in range(n_warmup):
        model.predict(texts[: min(32, len(texts))])

    t0 = time.perf_counter()
    y_pred, y_prob = model.predict(texts)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_sample = elapsed_ms / len(texts)
    return y_pred, y_prob, ms_per_sample


def tune_and_train_2stage(
    model_name: str,
    model_type: str,
    train_data: Dict[str, Any],
    dev_data: Dict[str, Any],
    test_data: Dict[str, Any],
    c_ad_grid: Sequence[float],
    c_pol_grid: Sequence[float],
    ad_cw_grid: Sequence[Optional[str]],
    pol_class_weight: Optional[str] = "balanced",
    text_field: str = "text_segmented",
    seed: int = SEED,
) -> Dict[str, Any]:
    """Tune C_ad, ad_class_weight, C_pol, and per-aspect Stage-1 thresholds on dev."""
    print(f"\n{'=' * 72}")
    print(f"[Tier 1] Tuning & Training: {model_name} ({model_type}) on field={text_field!r}")
    print(f"{'=' * 72}")

    train_texts = train_data[text_field]
    dev_texts = dev_data[text_field]
    test_texts = test_data[text_field]
    y_train = train_data["y"]
    y_dev = dev_data["y"]
    y_test = test_data["y"]

    t_start = time.perf_counter()

    # Fit FeatureUnion ONCE on train_texts for fast, leak-free dev grid search
    base_model = ClassicalABSAModel(
        model_type=model_type,
        use_word_ngram=True,
        use_char_ngram=True,
        use_lexicon=True,
        C_ad=c_ad_grid[0],
        C_pol=c_pol_grid[0],
        ad_class_weight=ad_cw_grid[0],
        pol_class_weight=pol_class_weight,
        text_field=text_field,
        random_state=seed,
    )
    X_train = base_model.fit_vectorizer(train_texts)
    X_dev = base_model.transform_texts(dev_texts)
    n_features = int(X_train.shape[1])
    print(f"Feature matrix shape: train={X_train.shape}, dev={X_dev.shape} ({n_features:,} features)")

    # Phase A: Tune Stage-1 (C_ad, ad_class_weight) ONLY (zero redundant Stage-2 fits)
    tuning_log_s1: List[Dict[str, Any]] = []
    best_s1_score = -1.0
    best_c_ad = float(c_ad_grid[0])
    best_ad_cw = ad_cw_grid[0]
    best_stage1_models: Optional[List[Any]] = None

    y_dev_bin = (y_dev > 0).astype(np.int64)
    for cw in ad_cw_grid:
        for c_ad in c_ad_grid:
            t_c = time.perf_counter()
            cand = ClassicalABSAModel(
                model_type=model_type,
                C_ad=c_ad,
                C_pol=c_pol_grid[0],
                ad_class_weight=cw,
                pol_class_weight=pol_class_weight,
                text_field=text_field,
                random_state=seed,
            )
            cand.vectorizer = base_model.vectorizer
            cand.feature_names_ = base_model.feature_names_
            cand.fit_stage1_from_features(X_train, y_train)
            _, bin_preds = cand.tune_stage1_thresholds_fast(X_dev, y_dev)

            # Compute exact AD Micro & Macro F1 directly from binary predictions
            tp = int(np.sum((y_dev_bin == 1) & (bin_preds == 1)))
            fp = int(np.sum((y_dev_bin == 0) & (bin_preds == 1)))
            fn = int(np.sum((y_dev_bin == 1) & (bin_preds == 0)))
            ad_micro = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            per_a_f1 = []
            for a_i in range(len(ASPECTS)):
                tp_a = int(np.sum((y_dev_bin[:, a_i] == 1) & (bin_preds[:, a_i] == 1)))
                fp_a = int(np.sum((y_dev_bin[:, a_i] == 0) & (bin_preds[:, a_i] == 1)))
                fn_a = int(np.sum((y_dev_bin[:, a_i] == 1) & (bin_preds[:, a_i] == 0)))
                f1_a = (2.0 * tp_a) / (2.0 * tp_a + fp_a + fn_a) if (2 * tp_a + fp_a + fn_a) > 0 else 0.0
                per_a_f1.append(f1_a)
            ad_macro = float(np.mean(per_a_f1))
            s1_obj = 0.5 * ad_micro + 0.5 * ad_macro
            dt_c = time.perf_counter() - t_c

            tuning_log_s1.append(
                {
                    "C_ad": float(c_ad),
                    "ad_class_weight": cw,
                    "ad_micro_f1": round(ad_micro, 4),
                    "ad_macro_f1": round(ad_macro, 4),
                    "objective": round(s1_obj, 5),
                    "elapsed_sec": round(dt_c, 2),
                }
            )
            print(
                f"  [Stage 1] C_ad={c_ad:<4} cw={str(cw):<8} -> "
                f"Dev AD Micro={ad_micro:.4f} Macro={ad_macro:.4f} ({dt_c:.1f}s)",
                flush=True,
            )
            if s1_obj > best_s1_score:
                best_s1_score = s1_obj
                best_c_ad = float(c_ad)
                best_ad_cw = cw
                best_stage1_models = cand.stage1_models_

    assert best_stage1_models is not None
    print(f"  => Best Stage-1 params: C_ad={best_c_ad}, ad_class_weight={best_ad_cw}", flush=True)

    # Phase B: Tune Stage-2 (C_pol) ONLY, reusing best Stage-1 models (zero redundant Stage-1 fits)
    tuning_log_s2: List[Dict[str, Any]] = []
    best_s2_score = -1.0
    best_c_pol = float(c_pol_grid[0])
    best_model: Optional[ClassicalABSAModel] = None

    for c_pol in c_pol_grid:
        t_c = time.perf_counter()
        cand = ClassicalABSAModel(
            model_type=model_type,
            C_ad=best_c_ad,
            C_pol=c_pol,
            ad_class_weight=best_ad_cw,
            pol_class_weight=pol_class_weight,
            text_field=text_field,
            random_state=seed,
        )
        cand.vectorizer = base_model.vectorizer
        cand.feature_names_ = base_model.feature_names_
        cand.stage1_models_ = best_stage1_models
        cand.fit_stage2_from_features(X_train, y_train)
        cand.tune_thresholds_from_features(X_dev, y_dev, metric="ad_f1")
        y_dev_pred, y_dev_prob_cand = cand.predict_from_features(X_dev)
        dev_m = compute_absa_metrics(y_dev, y_dev_pred, aspects=ASPECTS, y_prob=y_dev_prob_cand)
        summary = _extract_summary_scores(dev_m)
        dt_c = time.perf_counter() - t_c
        # Joint Micro-F1 + Joint Macro-F1 + Polarity Macro-F1 balanced objective
        s2_obj = (
            0.45 * summary["joint_micro_f1"]
            + 0.30 * summary["joint_macro_f1"]
            + 0.25 * summary["polarity_macro_f1"]
        )
        tuning_log_s2.append(
            {
                "C_pol": float(c_pol),
                "polarity_macro_f1": summary["polarity_macro_f1"],
                "joint_micro_f1": summary["joint_micro_f1"],
                "joint_macro_f1": summary["joint_macro_f1"],
                "objective": round(s2_obj, 5),
                "elapsed_sec": round(dt_c, 2),
            }
        )
        print(
            f"  [Stage 2] C_pol={c_pol:<4} -> "
            f"Dev Pol Macro={summary['polarity_macro_f1']:.4f} "
            f"Joint Micro={summary['joint_micro_f1']:.4f} "
            f"Joint Macro={summary['joint_macro_f1']:.4f} ({dt_c:.1f}s)",
            flush=True,
        )
        if s2_obj > best_s2_score:
            best_s2_score = s2_obj
            best_c_pol = float(c_pol)
            best_model = cand

    assert best_model is not None
    train_elapsed = time.perf_counter() - t_start
    print(
        f"  => Selected {model_name}: C_ad={best_c_ad}, ad_cw={best_ad_cw}, "
        f"C_pol={best_c_pol}, pol_cw={pol_class_weight} (elapsed {train_elapsed:.1f}s)"
    )
    print(
        "  => Tuned thresholds: "
        + ", ".join(f"{a}={best_model.thresholds_[i]:.2f}" for i, a in enumerate(ASPECTS))
    )

    # Final evaluation on Dev & Test with real end-to-end latency benchmark
    y_dev_pred, y_dev_prob, dev_ms = measure_inference(best_model, dev_texts)
    y_test_pred, y_test_prob, test_ms = measure_inference(best_model, test_texts)

    dev_metrics = compute_absa_metrics(y_dev, y_dev_pred, aspects=ASPECTS, y_prob=y_dev_prob)
    test_metrics = compute_absa_metrics(y_test, y_test_pred, aspects=ASPECTS, y_prob=y_test_prob)

    dev_sum = _extract_summary_scores(dev_metrics)
    test_sum = _extract_summary_scores(test_metrics)
    print("  " + format_metrics_summary(dev_metrics, model_name=f"{model_name}:dev"))
    print(
        "  "
        + format_metrics_summary(test_metrics, model_name=f"{model_name}:test")
        + f" | Latency={test_ms:.3f} ms/sample"
    )

    # Generate interpretability sanity-check explanations on classic contrasting Vietnamese reviews
    sample_texts = [
        "pin trâu , màn_hình đẹp nhưng camera chụp đêm quá tệ",
        "máy chạy mượt_mà , giá hợp_lý , nhân_viên tư_vấn nhiệt_tình",
        "chơi game hơi nóng máy và tụt pin nhanh , nhưng thiết_kế đẹp",
    ]
    sample_explanations = [best_model.explain(t, top_k=6) for t in sample_texts]

    return {
        "model": best_model,
        "y_dev_pred": y_dev_pred,
        "y_dev_prob": y_dev_prob,
        "dev_ms": dev_ms,
        "y_test_pred": y_test_pred,
        "y_test_prob": y_test_prob,
        "test_ms": test_ms,
        "dev_metrics": dev_metrics,
        "test_metrics": test_metrics,
        "dev_summary": dev_sum,
        "test_summary": test_sum,
        "train_time_sec": round(train_elapsed, 2),
        "n_features": n_features,
        "tuning_history": {
            "stage1": tuning_log_s1,
            "stage2": tuning_log_s2,
            "best": {
                "C_ad": best_c_ad,
                "ad_class_weight": best_ad_cw,
                "C_pol": best_c_pol,
                "pol_class_weight": pol_class_weight,
            },
        },
        "sample_explanations": sample_explanations,
    }


def run_ablation_study(
    train_data: Dict[str, Any],
    dev_data: Dict[str, Any],
    test_data: Dict[str, Any],
    step5_svm_result: Dict[str, Any],
    predictions_dir: Optional[Path] = None,
    metrics_dir: Optional[Path] = None,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Run the 5-step Pure-NLP Preprocessing, Feature & 2-Stage Architecture Ablation Study."""
    print(f"\n{'=' * 72}")
    print("[Tier 1] Running 5-Step Pure-NLP Preprocessing & Feature Ablation Study")
    print(f"{'=' * 72}")

    ablation_configs = [
        {
            "step": 1,
            "id": "step1_raw_word_direct4",
            "name": "1. Raw + Word TF-IDF (Direct 4c)",
            "description": "Baseline: Raw unprocessed text, Word TF-IDF (1,2) only, Direct 4-class Calibrated LinearSVC.",
            "text_field": "text",
            "use_word_ngram": True,
            "use_char_ngram": False,
            "use_lexicon": False,
            "model_type": "svm_direct4",
        },
        {
            "step": 2,
            "id": "step2_teencode_norm",
            "name": "2. + Teencode Normalization",
            "description": "Adds Unicode NFC, tone normalization, elongated char collapse, emoji mapping & domain teencode dictionary.",
            "text_field": "text_norm",
            "use_word_ngram": True,
            "use_char_ngram": False,
            "use_lexicon": False,
            "model_type": "svm_direct4",
        },
        {
            "step": 3,
            "id": "step3_word_segment",
            "name": "3. + Word Segmentation (pyvi)",
            "description": "Adds pyvi compound word segmentation (e.g. màn_hình, điện_thoại, nhân_viên).",
            "text_field": "text_segmented",
            "use_word_ngram": True,
            "use_char_ngram": False,
            "use_lexicon": False,
            "model_type": "svm_direct4",
        },
        {
            "step": 4,
            "id": "step4_char_lexicon",
            "name": "4. + Char (3,5) + Linguistic",
            "description": "Adds char_wb (3,5) subword TF-IDF + 36 pure-NLP linguistic features (negation, contrast, aspect cues, sentiment lexicon).",
            "text_field": "text_segmented",
            "use_word_ngram": True,
            "use_char_ngram": True,
            "use_lexicon": True,
            "model_type": "svm_direct4",
        },
    ]

    steps_output: List[Dict[str, Any]] = []
    y_train = train_data["y"]
    y_dev = dev_data["y"]
    y_test = test_data["y"]

    for cfg in ablation_configs:
        t0 = time.perf_counter()
        model = ClassicalABSAModel(
            model_type=cfg["model_type"],
            use_word_ngram=cfg["use_word_ngram"],
            use_char_ngram=cfg["use_char_ngram"],
            use_lexicon=cfg["use_lexicon"],
            C_ad=1.0,
            direct_class_weight=None,
            text_field=cfg["text_field"],
            random_state=seed,
        )
        model.fit(
            train_data[cfg["text_field"]],
            y_train,
            dev_texts=dev_data[cfg["text_field"]],
            y_dev=y_dev,
            tune_thresholds=False,
        )
        train_sec = time.perf_counter() - t0

        y_dev_pred, y_dev_prob, dev_ms = measure_inference(model, dev_data[cfg["text_field"]], n_warmup=0)
        y_test_pred, y_test_prob, test_ms = measure_inference(model, test_data[cfg["text_field"]], n_warmup=1)

        dev_m = compute_absa_metrics(y_dev, y_dev_pred, aspects=ASPECTS, y_prob=y_dev_prob)
        test_m = compute_absa_metrics(y_test, y_test_pred, aspects=ASPECTS, y_prob=y_test_prob)
        dev_sum = _extract_summary_scores(dev_m)
        test_sum = _extract_summary_scores(test_m)

        # Persist Step 4 (`classical_svm_direct4`) predictions & metrics for architecture ablation
        if cfg["step"] == 4 and predictions_dir is not None and metrics_dir is not None:
            meta_d4 = model.get_metadata()
            save_predictions(
                model_name="classical_svm_direct4",
                split="dev",
                ids=dev_data["ids"],
                y_true=y_dev,
                y_pred=y_dev_pred,
                y_prob=y_dev_prob,
                inference_time_ms_per_sample=float(dev_ms),
                extra={"model_type": "svm_direct4", "ablation_step": 4, "metadata": meta_d4},
                output_dir=predictions_dir,
                aspects=ASPECTS,
            )
            save_predictions(
                model_name="classical_svm_direct4",
                split="test",
                ids=test_data["ids"],
                y_true=y_test,
                y_pred=y_test_pred,
                y_prob=y_test_prob,
                inference_time_ms_per_sample=float(test_ms),
                extra={"model_type": "svm_direct4", "ablation_step": 4, "metadata": meta_d4},
                output_dir=predictions_dir,
                aspects=ASPECTS,
            )
            save_metrics(
                model_name="classical_svm_direct4",
                split="test",
                metrics=test_m,
                extra={
                    "tier": "Tier 1 - Classical Pure-NLP (Ablation Baseline)",
                    "model_type": "svm_direct4",
                    "metadata": meta_d4,
                    "train_time_sec": round(train_sec, 2),
                    "inference_time_ms_per_sample_test": round(float(test_ms), 4),
                },
                output_dir=metrics_dir,
            )

        n_feats = int(len(model.feature_names_)) if model.feature_names_ is not None else 0
        print(
            f"  Step {cfg['step']} | {cfg['name']:<34} | "
            f"Test AD={test_sum['ad_micro_f1']:.4f} Pol={test_sum['polarity_macro_f1']:.4f} "
            f"JointMi={test_sum['joint_micro_f1']:.4f} JointMa={test_sum['joint_macro_f1']:.4f} "
            f"({n_feats:,} feats, {train_sec:.1f}s)"
        )

        steps_output.append(
            {
                "step": cfg["step"],
                "id": cfg["id"],
                "name": cfg["name"],
                "description": cfg["description"],
                "model_type": cfg["model_type"],
                "text_field": cfg["text_field"],
                "feature_config": {
                    "use_word_ngram": cfg["use_word_ngram"],
                    "use_char_ngram": cfg["use_char_ngram"],
                    "use_lexicon": cfg["use_lexicon"],
                },
                "n_features": n_feats,
                "train_time_sec": round(train_sec, 2),
                "inference_time_ms_per_sample": round(float(test_ms), 4),
                "dev_summary": dev_sum,
                "test_summary": test_sum,
                "dev_metrics": dev_m,
                "test_metrics": test_m,
            }
        )

    # Step 5: 2-Stage Decoupled AD + Polarity with Dev Threshold Tuning (tuned classical_svm)
    s5_dev_sum = step5_svm_result["dev_summary"]
    s5_test_sum = step5_svm_result["test_summary"]
    s5_feats = step5_svm_result["n_features"]
    step5_name = "5. + 2-Stage + Dev Thresholds"
    print(
        f"  Step 5 | {step5_name:<34} | "
        f"Test AD={s5_test_sum['ad_micro_f1']:.4f} Pol={s5_test_sum['polarity_macro_f1']:.4f} "
        f"JointMi={s5_test_sum['joint_micro_f1']:.4f} JointMa={s5_test_sum['joint_macro_f1']:.4f} "
        f"({s5_feats:,} feats)"
    )

    steps_output.append(
        {
            "step": 5,
            "id": "step5_2stage_tuned",
            "name": step5_name,
            "description": (
                "Decouples binary Aspect Detection (Calibrated LinearSVC + per-aspect dev threshold) "
                "from 3-class Polarity (Calibrated LinearSVC class_weight='balanced')."
            ),
            "model_type": "svm_2stage",
            "text_field": "text_segmented",
            "feature_config": {
                "use_word_ngram": True,
                "use_char_ngram": True,
                "use_lexicon": True,
            },
            "n_features": s5_feats,
            "train_time_sec": step5_svm_result["train_time_sec"],
            "inference_time_ms_per_sample": round(float(step5_svm_result["test_ms"]), 4),
            "dev_summary": s5_dev_sum,
            "test_summary": s5_test_sum,
            "dev_metrics": step5_svm_result["dev_metrics"],
            "test_metrics": step5_svm_result["test_metrics"],
        }
    )

    # Compute exact step-over-step and cumulative deltas on Test metrics
    base_test = steps_output[0]["test_summary"]
    for idx, entry in enumerate(steps_output):
        cur = entry["test_summary"]
        prev = steps_output[idx - 1]["test_summary"] if idx > 0 else cur
        entry["deltas_test"] = {
            "vs_prev_ad_micro_f1": round(cur["ad_micro_f1"] - prev["ad_micro_f1"], 4),
            "vs_prev_polarity_macro_f1": round(
                cur["polarity_macro_f1"] - prev["polarity_macro_f1"], 4
            ),
            "vs_prev_joint_micro_f1": round(cur["joint_micro_f1"] - prev["joint_micro_f1"], 4),
            "vs_prev_joint_macro_f1": round(cur["joint_macro_f1"] - prev["joint_macro_f1"], 4),
            "vs_step1_ad_micro_f1": round(cur["ad_micro_f1"] - base_test["ad_micro_f1"], 4),
            "vs_step1_polarity_macro_f1": round(
                cur["polarity_macro_f1"] - base_test["polarity_macro_f1"], 4
            ),
            "vs_step1_joint_micro_f1": round(
                cur["joint_micro_f1"] - base_test["joint_micro_f1"], 4
            ),
            "vs_step1_joint_macro_f1": round(
                cur["joint_macro_f1"] - base_test["joint_macro_f1"], 4
            ),
        }

    return {
        "study_name": "Tier-1 Classical Pure-NLP Preprocessing, Feature & Architecture Ablation",
        "dataset": "UIT-ViSFD",
        "seed": seed,
        "steps": steps_output,
    }


def _persist_model_artifacts(
    model_name: str,
    result: Dict[str, Any],
    dev_data: Dict[str, Any],
    test_data: Dict[str, Any],
    models_dir: Path,
    predictions_dir: Path,
    metrics_dir: Path,
) -> Dict[str, str]:
    """Save model checkpoint, dev/test predictions, and standardized metrics JSONs."""
    ckpt_dir = models_dir / model_name
    result["model"].save(ckpt_dir)

    meta = result["model"].get_metadata()
    pred_extra = {
        "model_type": result["model"].model_type,
        "text_field": result["model"].text_field,
        "thresholds": meta["thresholds"],
        "hyperparams": meta["hyperparams"],
        "n_features": result["n_features"],
    }

    dev_pred_path = save_predictions(
        model_name=model_name,
        split="dev",
        ids=dev_data["ids"],
        y_true=dev_data["y"],
        y_pred=result["y_dev_pred"],
        y_prob=result["y_dev_prob"],
        inference_time_ms_per_sample=float(result["dev_ms"]),
        extra=pred_extra,
        output_dir=predictions_dir,
        aspects=ASPECTS,
    )
    test_pred_path = save_predictions(
        model_name=model_name,
        split="test",
        ids=test_data["ids"],
        y_true=test_data["y"],
        y_pred=result["y_test_pred"],
        y_prob=result["y_test_prob"],
        inference_time_ms_per_sample=float(result["test_ms"]),
        extra=pred_extra,
        output_dir=predictions_dir,
        aspects=ASPECTS,
    )

    metrics_extra = {
        "tier": "Tier 1 - Classical Pure-NLP",
        "model_type": result["model"].model_type,
        "metadata": meta,
        "train_time_sec": result["train_time_sec"],
        "inference_time_ms_per_sample_dev": round(float(result["dev_ms"]), 4),
        "inference_time_ms_per_sample_test": round(float(result["test_ms"]), 4),
        "tuning_history": result["tuning_history"],
        "sample_explanations": result["sample_explanations"],
    }
    dev_metrics_path = save_metrics(
        model_name=model_name,
        split="dev",
        metrics=result["dev_metrics"],
        extra=metrics_extra,
        output_dir=metrics_dir,
    )
    test_metrics_path = save_metrics(
        model_name=model_name,
        split="test",
        metrics=result["test_metrics"],
        extra=metrics_extra,
        output_dir=metrics_dir,
    )

    return {
        "checkpoint": str(ckpt_dir),
        "dev_predictions": str(dev_pred_path),
        "test_predictions": str(test_pred_path),
        "dev_metrics": str(dev_metrics_path),
        "test_metrics": str(test_metrics_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train & ablate Tier-1 Classical Pure-NLP ABSA models on UIT-ViSFD."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_PROCESSED_DIR,
        help="Directory containing processed {train,dev,test}.jsonl splits.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUTS_DIR,
        help="Root output directory (models/, predictions/, metrics/).",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    parser.add_argument(
        "--skip-ablation",
        action="store_true",
        help="Skip the 5-step preprocessing/feature ablation study.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use a smaller hyperparameter search grid for fast smoke testing.",
    )
    return parser.parse_args()


def main() -> None:
    _configure_utf8_console()
    args = parse_args()

    models_dir = args.output_dir / "models"
    predictions_dir = args.output_dir / "predictions"
    metrics_dir = args.output_dir / "metrics"
    for d in (models_dir, predictions_dir, metrics_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"Loading UIT-ViSFD processed splits from: {args.data_dir}")
    train_data = load_jsonl_split(args.data_dir / "train.jsonl")
    dev_data = load_jsonl_split(args.data_dir / "dev.jsonl")
    test_data = load_jsonl_split(args.data_dir / "test.jsonl")
    print(
        f"Loaded splits -> train: {len(train_data['ids'])}, "
        f"dev: {len(dev_data['ids'])}, test: {len(test_data['ids'])}"
    )

    if args.quick:
        svm_c_ad_grid = [0.5, 1.0]
        svm_c_pol_grid = [0.5, 1.0]
        svm_ad_cw_grid: List[Optional[str]] = ["balanced"]
        lr_c_ad_grid = [1.0, 2.0]
        lr_c_pol_grid = [1.0, 2.0]
    else:
        svm_c_ad_grid = [0.25, 0.5, 1.0]
        svm_c_pol_grid = [0.1, 0.25, 0.5, 1.0]
        svm_ad_cw_grid = [None, "balanced"]
        lr_c_ad_grid = [0.5, 1.0, 2.0, 4.0]
        lr_c_pol_grid = [0.5, 1.0, 2.0, 4.0]

    # 1. Train & Tune 2-Stage Calibrated LinearSVC (`classical_svm`)
    svm_res = tune_and_train_2stage(
        model_name="classical_svm",
        model_type="svm_2stage",
        train_data=train_data,
        dev_data=dev_data,
        test_data=test_data,
        c_ad_grid=svm_c_ad_grid,
        c_pol_grid=svm_c_pol_grid,
        ad_cw_grid=svm_ad_cw_grid,
        pol_class_weight="balanced",
        text_field="text_segmented",
        seed=args.seed,
    )
    svm_paths = _persist_model_artifacts(
        model_name="classical_svm",
        result=svm_res,
        dev_data=dev_data,
        test_data=test_data,
        models_dir=models_dir,
        predictions_dir=predictions_dir,
        metrics_dir=metrics_dir,
    )

    # 2. Train & Tune 2-Stage Logistic Regression (`classical_logreg`)
    lr_res = tune_and_train_2stage(
        model_name="classical_logreg",
        model_type="logreg_2stage",
        train_data=train_data,
        dev_data=dev_data,
        test_data=test_data,
        c_ad_grid=lr_c_ad_grid,
        c_pol_grid=lr_c_pol_grid,
        ad_cw_grid=["balanced"],
        pol_class_weight="balanced",
        text_field="text_segmented",
        seed=args.seed,
    )
    lr_paths = _persist_model_artifacts(
        model_name="classical_logreg",
        result=lr_res,
        dev_data=dev_data,
        test_data=test_data,
        models_dir=models_dir,
        predictions_dir=predictions_dir,
        metrics_dir=metrics_dir,
    )

    # 3. 5-Step Pure-NLP Preprocessing, Feature & Architecture Ablation Study
    ablation_path = metrics_dir / "classical_ablation.json"
    if not args.skip_ablation:
        ablation_report = run_ablation_study(
            train_data=train_data,
            dev_data=dev_data,
            test_data=test_data,
            step5_svm_result=svm_res,
            predictions_dir=predictions_dir,
            metrics_dir=metrics_dir,
            seed=args.seed,
        )
        with ablation_path.open("w", encoding="utf-8") as f:
            json.dump(ablation_report, f, ensure_ascii=False, indent=2)
        print(f"\nSaved 5-step ablation report to: {ablation_path}")

    print(f"\n{'=' * 72}")
    print("[Tier 1] COMPLETE — Saved Artifacts Summary")
    print(f"{'=' * 72}")
    print("classical_svm   :", json.dumps(svm_paths, ensure_ascii=False))
    print("classical_logreg:", json.dumps(lr_paths, ensure_ascii=False))
    if not args.skip_ablation:
        print("ablation        :", str(ablation_path))


if __name__ == "__main__":
    main()
