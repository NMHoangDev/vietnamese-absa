"""Master evaluation script: aggregates all predictions, runs significance tests,
linguistic error analysis, and generates all 300-DPI academic figures.

Usage:
    python scripts/evaluate_all.py
    python scripts/evaluate_all.py --split test --no-plots
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure project root is on sys.path and stdout/stderr use UTF-8 on Windows
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from src.evaluation.error_analysis import load_jsonl_dataset, run_error_analysis
from src.evaluation.metrics import (
    ASPECTS,
    compute_absa_metrics,
    format_metrics_summary,
    load_predictions,
    mcnemar_test,
    save_metrics,
)
from src.evaluation.visualizations import generate_all_figures

try:
    from src.config import (
        DATA_PROCESSED_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        PREDICTIONS_DIR,
    )
except Exception:
    DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
    PREDICTIONS_DIR = PROJECT_ROOT / "outputs" / "predictions"
    METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
    FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


def _discover_predictions(pred_dir: Path, split: str) -> Dict[str, Dict[str, Any]]:
    """Discover all `<model_name>_<split>.json` prediction files."""
    found: Dict[str, Dict[str, Any]] = {}
    if not pred_dir.exists():
        return found
    suffix = f"_{split}.json"
    for p in sorted(pred_dir.glob(f"*{suffix}")):
        try:
            payload = load_predictions(p)
        except Exception as exc:
            print(f"[WARN] Skipping invalid prediction file {p.name}: {exc}")
            continue
        model_name = str(payload.get("model_name") or p.name[: -len(suffix)])
        found[model_name] = payload
    return found


def _load_optional_json(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _align_pair_by_id(
    payload_a: Dict[str, Any], payload_b: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    yt_a = np.asarray(payload_a["y_true"], dtype=np.int64)
    yp_a = np.asarray(payload_a["y_pred"], dtype=np.int64)
    yp_b = np.asarray(payload_b["y_pred"], dtype=np.int64)

    ids_a = [int(i) for i in payload_a.get("ids", [])]
    ids_b = [int(i) for i in payload_b.get("ids", [])]
    if ids_a and ids_b and ids_a != ids_b:
        idx_b = {pid: idx for idx, pid in enumerate(ids_b)}
        if all(pid in idx_b for pid in ids_a):
            order = [idx_b[pid] for pid in ids_a]
            yp_b = yp_b[order]
    return yt_a, yp_a, yp_b


def _tier_label(model_name: str) -> str:
    low = model_name.lower()
    if low.startswith(("classical", "svm", "logreg", "tfidf")):
        return "Tier 1 (Classical)"
    if "bilstm" in low or "lstm" in low:
        return "Tier 2 (BiLSTM+Attn)"
    if any(k in low for k in ("phobert", "vit5", "xlmr", "transformer")):
        return "Tier 3 (Transformer)"
    return "Other"


def run_full_evaluation(
    split: str = "test",
    pred_dir: Path = PREDICTIONS_DIR,
    metrics_dir: Path = METRICS_DIR,
    data_dir: Path = DATA_PROCESSED_DIR,
    figures_dir: Path = FIGURES_DIR,
    make_plots: bool = True,
) -> Dict[str, Any]:
    """Run complete benchmark aggregation, McNemar tests, error slicing, and plotting."""
    pred_map = _discover_predictions(pred_dir, split)
    if not pred_map:
        raise FileNotFoundError(
            f"No prediction files matching '*_{split}.json' found in {pred_dir}"
        )

    dev_map = _discover_predictions(pred_dir, "dev") if split == "test" else {}

    print(f"=== Evaluating {len(pred_map)} model(s) on UIT-ViSFD [{split}] ===")
    models_eval: Dict[str, Dict[str, Any]] = {}
    leaderboard: List[Dict[str, Any]] = []

    for model_name, payload in sorted(pred_map.items()):
        m = compute_absa_metrics(
            y_true=payload["y_true"],
            y_pred=payload["y_pred"],
            aspects=ASPECTS,
            y_prob=payload.get("y_prob"),
        )
        latency = float(payload.get("inference_time_ms_per_sample", 0.0))
        extra = payload.get("extra", {}) or {}

        dev_summary: Optional[Dict[str, Any]] = None
        if model_name in dev_map:
            dev_m = compute_absa_metrics(
                y_true=dev_map[model_name]["y_true"],
                y_pred=dev_map[model_name]["y_pred"],
                aspects=ASPECTS,
                y_prob=dev_map[model_name].get("y_prob"),
            )
            dev_summary = dev_m["summary"]

        save_metrics(
            model_name=model_name,
            split=split,
            metrics=m,
            extra={
                "inference_time_ms_per_sample": latency,
                "tier": _tier_label(model_name),
                "source_extra": extra,
            },
            output_dir=metrics_dir,
        )

        models_eval[model_name] = {
            "tier": _tier_label(model_name),
            "inference_time_ms_per_sample": latency,
            "summary": m["summary"],
            "dev_summary": dev_summary,
            "aspect_detection": m["aspect_detection"],
            "polarity": m["polarity"],
            "joint_absa": m["joint_absa"],
            "per_aspect_joint": m["per_aspect_joint"],
            "confusion_matrix_4class": m["confusion_matrix_4class"],
            "extra": extra,
        }

        leaderboard.append(
            {
                "model_name": model_name,
                "tier": _tier_label(model_name),
                "ad_micro_f1": m["summary"]["ad_micro_f1"],
                "ad_macro_f1": m["summary"]["ad_macro_f1"],
                "polarity_macro_f1": m["summary"]["polarity_macro_f1"],
                "polarity_accuracy": m["summary"]["polarity_accuracy"],
                "polarity_e2e_macro_f1": m["summary"]["polarity_e2e_macro_f1"],
                "joint_micro_f1": m["summary"]["joint_micro_f1"],
                "joint_macro_f1": m["summary"]["joint_macro_f1"],
                "macro_4class_f1": m["summary"]["macro_4class_f1"],
                "exact_match_review_ratio": m["summary"]["exact_match_review_ratio"],
                "inference_time_ms_per_sample": latency,
            }
        )
        print("  " + format_metrics_summary(m, model_name))

    leaderboard.sort(key=lambda r: r["joint_micro_f1"], reverse=True)
    best_model = leaderboard[0]["model_name"]

    # Pairwise McNemar statistical significance tests
    model_names = sorted(pred_map.keys())
    significance: Dict[str, Dict[str, Any]] = {}
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            ma, mb = model_names[i], model_names[j]
            yt, ya, yb = _align_pair_by_id(pred_map[ma], pred_map[mb])
            if ya.shape == yb.shape:
                key = f"{ma}__vs__{mb}"
                res = mcnemar_test(yt, ya, yb, level="cell")
                res["model_a"] = ma
                res["model_b"] = mb
                significance[key] = res

    # Load optional ablation JSONs if generated by model workers
    classical_ablation = _load_optional_json(metrics_dir / "classical_ablation.json")
    bilstm_samples = _load_optional_json(metrics_dir / "bilstm_attention_samples.json")

    comparison_summary: Dict[str, Any] = {
        "split": split,
        "aspects": list(ASPECTS),
        "best_model": best_model,
        "leaderboard": leaderboard,
        "models": models_eval,
        "significance_tests_mcnemar": significance,
        "ablation_files": {
            "classical_ablation_present": classical_ablation is not None,
            "bilstm_samples_present": bilstm_samples is not None,
        },
    }

    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_path = metrics_dir / "comparison_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(comparison_summary, f, ensure_ascii=False, indent=2)
    print(f"[OK] Saved comparison summary -> {summary_path}")

    # Run pure-NLP linguistic error analysis on split JSONL
    split_jsonl = data_dir / f"{split}.jsonl"
    error_report: Optional[Dict[str, Any]] = None
    if split_jsonl.exists():
        records = load_jsonl_dataset(split_jsonl)
        error_report = run_error_analysis(
            records=records,
            predictions_by_model=pred_map,
            output_path=metrics_dir / "error_analysis.json",
        )
        print(f"[OK] Saved linguistic error analysis -> {metrics_dir / 'error_analysis.json'}")
    else:
        print(f"[WARN] Dataset file not found at {split_jsonl}; skipping linguistic error analysis.")

    # Generate high-DPI academic plots
    saved_figures: Dict[str, str] = {}
    if make_plots:
        saved_figures = generate_all_figures(
            comparison_summary=comparison_summary,
            error_analysis=error_report,
            classical_ablation=classical_ablation,
            data_processed_dir=data_dir,
            figures_dir=figures_dir,
        )
        comparison_summary["generated_figures"] = saved_figures
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(comparison_summary, f, ensure_ascii=False, indent=2)
        print(f"[OK] Generated {len(saved_figures)} figures in {figures_dir}:")
        for k, v in saved_figures.items():
            print(f"     - {k}: {v}")

    # Pretty leaderboard print
    print("\n=== LEADERBOARD (sorted by Joint Micro-F1) ===")
    header = (
        f"{'Model':<24} {'Tier':<20} {'AD-Mic':>7} {'Pol-Mac':>8} "
        f"{'Jnt-Mic':>8} {'Jnt-Mac':>8} {'4C-Mac':>7} {'Exact':>7} {'ms/smp':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in leaderboard:
        print(
            f"{row['model_name']:<24} {row['tier']:<20} "
            f"{row['ad_micro_f1']*100:6.2f}% {row['polarity_macro_f1']*100:7.2f}% "
            f"{row['joint_micro_f1']*100:7.2f}% {row['joint_macro_f1']*100:7.2f}% "
            f"{row['macro_4class_f1']*100:6.2f}% {row['exact_match_review_ratio']*100:6.2f}% "
            f"{row['inference_time_ms_per_sample']:8.2f}"
        )

    return comparison_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate all Vietnamese ABSA models, run McNemar tests, error analysis, and plots."
    )
    parser.add_argument("--split", type=str, default="test", choices=["dev", "test"])
    parser.add_argument("--pred-dir", type=Path, default=PREDICTIONS_DIR)
    parser.add_argument("--metrics-dir", type=Path, default=METRICS_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG figures.")
    args = parser.parse_args()

    run_full_evaluation(
        split=args.split,
        pred_dir=args.pred_dir,
        metrics_dir=args.metrics_dir,
        data_dir=args.data_dir,
        figures_dir=args.figures_dir,
        make_plots=not args.no_plots,
    )


if __name__ == "__main__":
    main()
