"""Publication-grade (300 DPI) academic visualizations for Vietnamese ABSA (UIT-ViSFD).

Generates six figures in `outputs/figures/`:
1. `eda_aspect_polarity_dist.png`   - Dataset aspect & polarity distribution + split overview
2. `model_comparison_bar.png`       - Tier 1 vs Tier 2 vs Tier 3 benchmark bar chart
3. `per_aspect_f1_heatmap.png`      - Models x 10 Aspects Joint F1 heatmap (+ Macro Avg)
4. `ablation_study.png`             - Pure-NLP preprocessing & architecture ablations
5. `linguistic_error_slices.png`    - Joint F1 across pure-NLP linguistic error slices
6. `confusion_matrix_best.png`      - 4x4 confusion matrix of best model + error taxonomy
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.metrics import ASPECTS, ID_TO_LABEL

try:
    from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, METRICS_DIR
except Exception:
    _ROOT = Path(__file__).resolve().parents[2]
    DATA_PROCESSED_DIR = _ROOT / "data" / "processed"
    METRICS_DIR = _ROOT / "outputs" / "metrics"
    FIGURES_DIR = _ROOT / "outputs" / "figures"


# Academic visual palette (colorblind-friendly, crisp print contrast)
POLARITY_COLORS = {
    "Negative": "#DC2626",  # Crimson Red
    "Neutral": "#D97706",   # Warm Amber
    "Positive": "#059669",  # Emerald Green
}

TIER_COLORS = {
    "tier1": "#64748B",  # Slate Blue-Gray
    "tier2": "#2563EB",  # Royal Blue
    "tier3": "#7C3AED",  # Deep Violet
    "other": "#0891B2",  # Teal
}

MODEL_DISPLAY_NAMES = {
    "classical_svm": "T1: SVM (2-Stage)",
    "classical_svm_2stage": "T1: SVM (2-Stage)",
    "classical_logreg": "T1: LogReg (2-Stage)",
    "classical_logreg_2stage": "T1: LogReg (2-Stage)",
    "classical_svm_direct4": "T1: SVM (Direct 4-Class)",
    "bilstm_maxpool": "T2: BiLSTM-MaxPool",
    "bilstm_attention": "T2: BiLSTM + Aspect-Attn",
    "phobert_vanilla": "T3: PhoBERT (CLS Vanilla)",
    "phobert_multitask": "T3: PhoBERT Multi-Task",
    "xlmr_multitask": "T3: XLM-R Multi-Task",
    "vit5_seq2seq": "T3: ViT5 Seq2Seq",
    "vit5": "T3: ViT5 Seq2Seq",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.2,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.15,
        }
    )


def _display_name(model_name: str) -> str:
    if model_name in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[model_name]
    low = model_name.lower()
    if low.startswith(("classical", "svm", "logreg")):
        return f"T1: {model_name}"
    if "bilstm" in low or "lstm" in low:
        return f"T2: {model_name}"
    if any(k in low for k in ("phobert", "vit5", "xlmr", "transformer")):
        return f"T3: {model_name}"
    return model_name


def _model_tier(model_name: str) -> str:
    low = model_name.lower()
    if low.startswith(("classical", "svm", "logreg", "tfidf")):
        return "tier1"
    if "bilstm" in low or "lstm" in low:
        return "tier2"
    if any(k in low for k in ("phobert", "vit5", "xlmr", "transformer")):
        return "tier3"
    return "other"


def _tier_sort_key(model_name: str, joint_f1: float = 0.0) -> Tuple[int, float, str]:
    order = {"tier1": 1, "tier2": 2, "tier3": 3, "other": 4}
    return (order[_model_tier(model_name)], joint_f1, model_name)


def _style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.45, color="#94A3B8")
        ax.set_axisbelow(True)


def _load_split_counts_from_jsonl(
    data_dir: Path,
) -> Tuple[Dict[str, int], Dict[str, Dict[str, int]]]:
    """Compute exact split sizes and per-aspect polarity counts directly from processed JSONL."""
    split_counts: Dict[str, int] = {}
    aspect_pol: Dict[str, Dict[str, int]] = {
        a: {"Negative": 0, "Neutral": 0, "Positive": 0} for a in ASPECTS
    }
    for split in ("train", "dev", "test"):
        p = data_dir / f"{split}.jsonl"
        if not p.exists():
            continue
        count = 0
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                count += 1
                vec = rec.get("label_vector") or []
                for idx, val in enumerate(vec[: len(ASPECTS)]):
                    v = int(val)
                    if v in (1, 2, 3):
                        aspect_pol[ASPECTS[idx]][ID_TO_LABEL[v]] += 1
        split_counts[split] = count
    return split_counts, aspect_pol


def plot_eda_aspect_polarity_dist(
    data_processed_dir: Union[str, Path] = DATA_PROCESSED_DIR,
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Plot stacked aspect-polarity distribution and split/polarity overview (300 DPI)."""
    _configure_matplotlib()
    data_dir = Path(data_processed_dir)
    out = (
        Path(output_path)
        if output_path is not None
        else Path(FIGURES_DIR) / "eda_aspect_polarity_dist.png"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    split_counts, aspect_pol = _load_split_counts_from_jsonl(data_dir)
    if not split_counts and (data_dir / "eda_stats.json").exists():
        with (data_dir / "eda_stats.json").open("r", encoding="utf-8") as f:
            eda = json.load(f)
        split_counts = eda.get("split_counts", {})
        raw_ap = eda.get("aspect_polarity_counts", {})
        for a in ASPECTS:
            if a in raw_ap:
                for pol in ("Negative", "Neutral", "Positive"):
                    aspect_pol[a][pol] = int(raw_ap[a].get(pol, 0))

    # Sort aspects by total mention frequency descending
    totals = {
        a: sum(aspect_pol[a][p] for p in ("Negative", "Neutral", "Positive"))
        for a in ASPECTS
    }
    sorted_aspects = sorted(ASPECTS, key=lambda a: totals[a], reverse=True)
    neg_vals = np.array([aspect_pol[a]["Negative"] for a in sorted_aspects])
    neu_vals = np.array([aspect_pol[a]["Neutral"] for a in sorted_aspects])
    pos_vals = np.array([aspect_pol[a]["Positive"] for a in sorted_aspects])
    tot_vals = neg_vals + neu_vals + pos_vals

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [2.2, 1.0]}
    )

    y_pos = np.arange(len(sorted_aspects))
    ax1.barh(
        y_pos, pos_vals, color=POLARITY_COLORS["Positive"], label="Positive", height=0.68
    )
    ax1.barh(
        y_pos,
        neu_vals,
        left=pos_vals,
        color=POLARITY_COLORS["Neutral"],
        label="Neutral",
        height=0.68,
    )
    ax1.barh(
        y_pos,
        neg_vals,
        left=pos_vals + neu_vals,
        color=POLARITY_COLORS["Negative"],
        label="Negative",
        height=0.68,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(sorted_aspects, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Số lượt đề cập khía cạnh (Aspect Mentions)")
    ax1.set_title("Phân bố 10 Khía cạnh & Cảm xúc trên UIT-ViSFD")
    _style_axes(ax1, grid_axis="x")

    max_tot = max(int(tot_vals.max()), 1)
    grand_mentions = max(int(tot_vals.sum()), 1)
    ax1.set_xlim(0, max_tot * 1.18)
    for i, total in enumerate(tot_vals):
        pct = 100.0 * total / grand_mentions
        ax1.text(
            total + max_tot * 0.015,
            i,
            f"{int(total):,} ({pct:.1f}%)",
            va="center",
            fontsize=8.8,
            color="#1E293B",
            fontweight="normal",
        )
    ax1.legend(loc="lower right", title="Cực tính (Polarity)")

    # Right panel: overall polarity imbalance bar chart + split summary annotation
    pol_names = ["Positive", "Negative", "Neutral"]
    pol_totals = [int(pos_vals.sum()), int(neg_vals.sum()), int(neu_vals.sum())]
    pol_colors = [POLARITY_COLORS[p] for p in pol_names]
    x_pol = np.arange(len(pol_names))
    bars = ax2.bar(x_pol, pol_totals, color=pol_colors, width=0.58)
    ax2.set_xticks(x_pol)
    ax2.set_xticklabels(pol_names, fontweight="bold")
    ax2.set_ylabel("Tổng số nhãn (Mentions)")
    ax2.set_title("Mất cân bằng Cực tính Toàn bộ Tập dữ liệu")
    _style_axes(ax2, grid_axis="y")
    ax2.set_ylim(0, max(pol_totals + [1]) * 1.22)

    for bar, val in zip(bars, pol_totals):
        pct = 100.0 * val / grand_mentions
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(pol_totals + [1]) * 0.025,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#1E293B",
        )

    total_reviews = sum(split_counts.values())
    split_text = (
        f"Tổng cộng: {total_reviews:,} đánh giá\n"
        f"Train: {split_counts.get('train', 0):,} | "
        f"Dev: {split_counts.get('dev', 0):,} | "
        f"Test: {split_counts.get('test', 0):,}\n"
        f"Tổng cặp (Aspect, Polarity): {grand_mentions:,}"
    )
    ax2.text(
        0.5,
        -0.22,
        split_text,
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    fig.suptitle(
        "Thống kê Khám phá Dữ liệu (EDA) — UIT-ViSFD Vietnamese Smartphone Reviews",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_model_comparison_bar(
    comparison_summary: Dict[str, Any],
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Plot Tier 1 vs Tier 2 vs Tier 3 comparison across headline ABSA metrics (300 DPI)."""
    _configure_matplotlib()
    out = (
        Path(output_path)
        if output_path is not None
        else Path(FIGURES_DIR) / "model_comparison_bar.png"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    models_dict = comparison_summary.get("models", {})
    if not models_dict:
        raise ValueError("comparison_summary['models'] is empty.")

    ordered = sorted(
        models_dict.keys(),
        key=lambda m: _tier_sort_key(m, models_dict[m]["summary"]["joint_micro_f1"]),
    )

    metrics_spec = [
        ("ad_micro_f1", "AD Micro-F1", "#3B82F6"),
        ("polarity_macro_f1", "Polarity Macro-F1", "#10B981"),
        ("joint_micro_f1", "Joint Micro-F1", "#7C3AED"),
        ("joint_macro_f1", "Joint Macro-F1", "#F59E0B"),
    ]

    x = np.arange(len(ordered))
    n_metrics = len(metrics_spec)
    width = 0.78 / n_metrics

    fig, ax = plt.subplots(figsize=(max(10.5, 1.65 * len(ordered) + 2.5), 5.6))

    for i, (mkey, mlabel, color) in enumerate(metrics_spec):
        vals = [100.0 * models_dict[m]["summary"].get(mkey, 0.0) for m in ordered]
        offset = (i - (n_metrics - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=mlabel, color=color)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.8,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#1E293B",
                rotation=0 if len(ordered) <= 6 else 90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [_display_name(m) for m in ordered],
        rotation=15 if len(ordered) > 5 else 0,
        ha="right" if len(ordered) > 5 else "center",
        fontweight="bold",
    )
    ax.set_ylabel("F1-Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title("So sánh Hiệu năng 3 Tầng Kiến trúc NLP trên Tập Test UIT-ViSFD")
    _style_axes(ax, grid_axis="y")
    ax.legend(loc="upper left", ncol=4, bbox_to_anchor=(0.0, 1.02))

    # Subtle vertical dividers between tiers
    tiers = [_model_tier(m) for m in ordered]
    for idx in range(1, len(tiers)):
        if tiers[idx] != tiers[idx - 1]:
            ax.axvline(idx - 0.5, color="#94A3B8", linestyle=":", linewidth=1.2)

    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_per_aspect_f1_heatmap(
    comparison_summary: Dict[str, Any],
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Plot models x 10 canonical aspects Joint F1 heatmap (+ Macro Avg) at 300 DPI."""
    _configure_matplotlib()
    out = (
        Path(output_path)
        if output_path is not None
        else Path(FIGURES_DIR) / "per_aspect_f1_heatmap.png"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    models_dict = comparison_summary.get("models", {})
    if not models_dict:
        raise ValueError("comparison_summary['models'] is empty.")

    ordered = sorted(
        models_dict.keys(),
        key=lambda m: _tier_sort_key(m, models_dict[m]["summary"]["joint_micro_f1"]),
    )

    # Extract aspect support from the first model
    first_pa = models_dict[ordered[0]]["per_aspect_joint"]
    col_labels = [
        f"{a}\n(n={first_pa[a]['support']})" for a in ASPECTS
    ] + ["MACRO\nAVG"]

    mat = np.zeros((len(ordered), len(ASPECTS) + 1), dtype=np.float64)
    for r_idx, m in enumerate(ordered):
        pa = models_dict[m]["per_aspect_joint"]
        for c_idx, a in enumerate(ASPECTS):
            mat[r_idx, c_idx] = 100.0 * pa[a]["f1"]
        mat[r_idx, -1] = 100.0 * models_dict[m]["summary"]["joint_macro_f1"]

    fig, ax = plt.subplots(figsize=(13.2, max(4.2, 0.72 * len(ordered) + 1.8)))
    vmin = max(0.0, float(np.floor(mat.min() / 5.0) * 5.0) - 5.0)
    vmax = min(100.0, float(np.ceil(mat.max() / 5.0) * 5.0) + 5.0)
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=9, fontweight="bold")
    ax.set_yticks(np.arange(len(ordered)))
    ax.set_yticklabels([_display_name(m) for m in ordered], fontsize=9.5, fontweight="bold")

    mid = (vmin + vmax) / 2.0
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            txt_color = "#FFFFFF" if val >= mid + (vmax - vmin) * 0.12 else "#0F172A"
            weight = "bold" if c == mat.shape[1] - 1 or val == mat[:, c].max() else "normal"
            ax.text(
                c,
                r,
                f"{val:.1f}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9.2,
                fontweight=weight,
            )

    # Separator line before Macro Avg column
    ax.axvline(len(ASPECTS) - 0.5, color="#FFFFFF", linewidth=2.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Joint (Aspect, Polarity) F1 (%)", fontweight="bold")

    ax.set_title(
        "Bản đồ nhiệt (Heatmap) Joint ABSA F1 (%) theo từng Khía cạnh trên Tập Test UIT-ViSFD\n"
        "(In đậm: giá trị cao nhất trên từng khía cạnh)"
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _extract_classical_ablation_rows(
    ablation_data: Any,
) -> List[Tuple[str, float, float]]:
    """Flexibly parse `classical_ablation.json` into [(step_label, ad_f1_pct, joint_f1_pct)]."""
    rows: List[Tuple[str, float, float]] = []
    if not ablation_data:
        return rows

    def _pull_scores(entry: Dict[str, Any]) -> Tuple[float, float]:
        # Handle nested test/dev metrics or flat summary dict
        for container_key in ("test_metrics", "test", "metrics", "dev_metrics", "dev"):
            if isinstance(entry.get(container_key), dict):
                c = entry[container_key]
                if "summary" in c:
                    s = c["summary"]
                    return (
                        100.0 * float(s.get("ad_micro_f1", 0.0)),
                        100.0 * float(s.get("joint_micro_f1", 0.0)),
                    )
                if "joint_absa" in c and "aspect_detection" in c:
                    return (
                        100.0 * float(c["aspect_detection"].get("micro_f1", 0.0)),
                        100.0 * float(c["joint_absa"].get("micro_f1", 0.0)),
                    )
                if "joint_micro_f1" in c:
                    return (
                        100.0 * float(c.get("ad_micro_f1", 0.0)),
                        100.0 * float(c.get("joint_micro_f1", 0.0)),
                    )
        if "summary" in entry and isinstance(entry["summary"], dict):
            s = entry["summary"]
            return (
                100.0 * float(s.get("ad_micro_f1", 0.0)),
                100.0 * float(s.get("joint_micro_f1", 0.0)),
            )
        ad = float(entry.get("ad_micro_f1", entry.get("ad_f1", 0.0)))
        jt = float(entry.get("joint_micro_f1", entry.get("joint_f1", 0.0)))
        if ad <= 1.0 and jt <= 1.0:
            ad *= 100.0
            jt *= 100.0
        return ad, jt

    items: List[Tuple[str, Dict[str, Any]]] = []
    if isinstance(ablation_data, list):
        for idx, item in enumerate(ablation_data):
            if isinstance(item, dict):
                lbl = str(item.get("name") or item.get("step") or item.get("variant") or f"Step {idx+1}")
                items.append((lbl, item))
    elif isinstance(ablation_data, dict):
        if isinstance(ablation_data.get("steps"), list):
            for idx, item in enumerate(ablation_data["steps"]):
                lbl = str(item.get("name") or item.get("step") or item.get("variant") or f"Step {idx+1}")
                items.append((lbl, item))
        elif isinstance(ablation_data.get("results"), list):
            for idx, item in enumerate(ablation_data["results"]):
                lbl = str(item.get("name") or item.get("step") or item.get("variant") or f"Step {idx+1}")
                items.append((lbl, item))
        elif isinstance(ablation_data.get("results"), dict):
            for k, v in ablation_data["results"].items():
                if isinstance(v, dict):
                    items.append((str(v.get("label", k)), v))
        else:
            for k, v in ablation_data.items():
                if isinstance(v, dict) and k not in ("meta", "config"):
                    items.append((str(v.get("label", v.get("name", k))), v))

    for lbl, entry in items:
        ad, jt = _pull_scores(entry)
        if ad > 0 or jt > 0:
            short_lbl = lbl if len(lbl) <= 34 else lbl[:31] + "..."
            rows.append((short_lbl, ad, jt))
    return rows


def plot_ablation_study(
    comparison_summary: Dict[str, Any],
    classical_ablation: Optional[Any] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Plot 2-panel ablation study: Preprocessing/Feature Ablation + Architecture Ablation."""
    _configure_matplotlib()
    out = (
        Path(output_path)
        if output_path is not None
        else Path(FIGURES_DIR) / "ablation_study.png"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    preproc_rows = _extract_classical_ablation_rows(classical_ablation)
    models_dict = comparison_summary.get("models", {})

    # Select architecture ablation pairs from available models
    arch_candidates = [
        "classical_svm_direct4",
        "classical_svm",
        "bilstm_maxpool",
        "bilstm_attention",
        "phobert_vanilla",
        "phobert_multitask",
        "vit5_seq2seq",
    ]
    arch_models = [m for m in arch_candidates if m in models_dict]
    if len(arch_models) < 2:
        arch_models = sorted(
            models_dict.keys(),
            key=lambda m: _tier_sort_key(m, models_dict[m]["summary"]["joint_micro_f1"]),
        )

    has_left = len(preproc_rows) >= 2
    if has_left:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))
    else:
        fig, ax2 = plt.subplots(1, 1, figsize=(8.5, 5.2))
        ax1 = None

    # Panel A: Classical Pure-NLP Preprocessing & Feature Ablation
    if ax1 is not None:
        labels = [r[0] for r in preproc_rows]
        ad_vals = [r[1] for r in preproc_rows]
        jt_vals = [r[2] for r in preproc_rows]
        y = np.arange(len(labels))
        h = 0.36
        b1 = ax1.barh(y - h / 2, ad_vals, height=h, color="#3B82F6", label="AD Micro-F1")
        b2 = ax1.barh(y + h / 2, jt_vals, height=h, color="#7C3AED", label="Joint Micro-F1")

        ax1.set_yticks(y)
        ax1.set_yticklabels(labels, fontsize=9, fontweight="bold")
        ax1.invert_yaxis()
        ax1.set_xlabel("F1-Score (%)")
        ax1.set_xlim(0, max(ad_vals + jt_vals + [80]) * 1.24)
        ax1.set_ylim(len(labels) - 0.35, -0.95)
        ax1.set_title("(A) Khảo sát Cắt bỏ Tiền xử lý & Đặc trưng Thuần NLP", pad=12)
        _style_axes(ax1, grid_axis="x")

        base_jt = jt_vals[0]
        for bar, v in zip(b1, ad_vals):
            ax1.text(v + 0.8, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.3)
        for idx, (bar, v) in enumerate(zip(b2, jt_vals)):
            delta = v - base_jt
            suffix = f" ({delta:+.1f})" if idx > 0 else ""
            ax1.text(
                v + 0.8,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%{suffix}",
                va="center",
                fontsize=8.3,
                fontweight="bold",
                color="#4C1D95",
            )
        ax1.legend(loc="upper center", ncol=2, frameon=True)

    # Panel B: Architecture Ablation across Tiers
    x = np.arange(len(arch_models))
    w = 0.25
    ad_m = [100.0 * models_dict[m]["summary"]["ad_micro_f1"] for m in arch_models]
    jm_m = [100.0 * models_dict[m]["summary"]["joint_micro_f1"] for m in arch_models]
    jM_m = [100.0 * models_dict[m]["summary"]["joint_macro_f1"] for m in arch_models]

    bars_ad = ax2.bar(x - w, ad_m, width=w * 0.92, color="#3B82F6", label="AD Micro-F1")
    bars_jm = ax2.bar(x, jm_m, width=w * 0.92, color="#7C3AED", label="Joint Micro-F1")
    bars_jM = ax2.bar(x + w, jM_m, width=w * 0.92, color="#F59E0B", label="Joint Macro-F1")

    for bars in (bars_ad, bars_jm, bars_jM):
        for bar in bars:
            h_val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h_val + 0.8,
                f"{h_val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [_display_name(m) for m in arch_models], rotation=18, ha="right", fontweight="bold"
    )
    ax2.set_ylabel("F1-Score (%)")
    ax2.set_ylim(0, 114)
    title_prefix = "(B) " if has_left else ""
    ax2.set_title(f"{title_prefix}Khảo sát Cắt bỏ Kiến trúc Mô hình (Architecture Ablation)", pad=12)
    _style_axes(ax2, grid_axis="y")
    ax2.legend(loc="upper center", ncol=3, frameon=True)

    fig.suptitle(
        "Nghiên cứu Cắt bỏ (Ablation Study) — Đóng góp của Tiền xử lý & Cơ chế Attention/Multi-Task",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_linguistic_error_slices(
    error_analysis: Dict[str, Any],
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Plot Joint Micro-F1 across pure-NLP Vietnamese linguistic slices for representative models."""
    _configure_matplotlib()
    out = (
        Path(output_path)
        if output_path is not None
        else Path(FIGURES_DIR) / "linguistic_error_slices.png"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    slice_metrics = error_analysis.get("slice_metrics", {})
    slice_stats = error_analysis.get("slice_stats", {})
    tier_reps = error_analysis.get("tier_representatives", {})

    # Pick tier representatives first, else all models
    selected_models: List[str] = []
    for key in ("tier1_classical", "tier2_bilstm", "tier3_transformer"):
        m = tier_reps.get(key)
        if m and m not in selected_models:
            selected_models.append(m)
    if not selected_models:
        selected_models = list(error_analysis.get("models", []))[:4]

    target_slices = [
        ("all", "Toàn bộ Test"),
        ("contrasting_clauses", "Mệnh đề tương phản"),
        ("contrasting_mixed_polarity", "Tương phản trái chiều"),
        ("negation", "Câu phủ định"),
        ("multi_aspect_high", "Đa khía cạnh (>=3)"),
        ("teencode_heavy", "Teencode / Slang"),
        ("rare_aspects", "Khía cạnh hiếm"),
        ("short_reviews", "Câu ngắn (<=22 từ)"),
        ("long_reviews", "Câu dài (>44 từ)"),
    ]
    active_slices = [
        (sk, lbl)
        for sk, lbl in target_slices
        if sk in slice_metrics and slice_stats.get(sk, {}).get("count", 0) > 0
    ]

    x = np.arange(len(active_slices))
    n_models = max(len(selected_models), 1)
    width = 0.78 / n_models
    palette = ["#64748B", "#2563EB", "#7C3AED", "#059669"]

    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    for i, m in enumerate(selected_models):
        vals = [
            100.0 * slice_metrics[sk].get(m, {}).get("joint_micro_f1", 0.0)
            for sk, _ in active_slices
        ]
        offset = (i - (n_models - 1) / 2.0) * width
        color = TIER_COLORS.get(_model_tier(m), palette[i % len(palette)])
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=_display_name(m),
            color=color,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.8,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    x_labels = [
        f"{lbl}\n(n={slice_stats[sk]['count']})" for sk, lbl in active_slices
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=16, ha="right", fontweight="bold")
    ax.set_ylabel("Joint (Aspect, Polarity) Micro-F1 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Đánh giá theo Lát cắt Ngôn ngữ học Thuần NLP (Linguistic Error Slicing)")
    _style_axes(ax, grid_axis="y")
    ax.legend(loc="upper right", ncol=min(3, n_models))

    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_confusion_matrix_best(
    comparison_summary: Dict[str, Any],
    error_analysis: Optional[Dict[str, Any]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Plot 4x4 row-normalized confusion matrix of best model + 3-tier error taxonomy."""
    _configure_matplotlib()
    out = (
        Path(output_path)
        if output_path is not None
        else Path(FIGURES_DIR) / "confusion_matrix_best.png"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    best_model = comparison_summary.get("best_model")
    models_dict = comparison_summary.get("models", {})
    if not best_model or best_model not in models_dict:
        best_model = max(
            models_dict.keys(),
            key=lambda m: models_dict[m]["summary"]["joint_micro_f1"],
        )

    cm = np.asarray(models_dict[best_model]["confusion_matrix_4class"], dtype=np.int64)
    labels = ["None", "Negative", "Neutral", "Positive"]
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = 100.0 * cm / row_sums

    has_tax = error_analysis is not None and bool(error_analysis.get("error_taxonomy"))
    if has_tax:
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.25]}
        )
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(6.8, 5.4))
        ax2 = None

    im = ax1.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=100.0)
    ax1.set_xticks(np.arange(4))
    ax1.set_xticklabels(labels, fontweight="bold")
    ax1.set_yticks(np.arange(4))
    ax1.set_yticklabels(labels, fontweight="bold")
    ax1.set_xlabel("Nhãn Dự đoán (Predicted)")
    ax1.set_ylabel("Nhãn Thực tế (Gold)")
    ax1.set_title(f"(A) Ma trận Nhầm lẫn 4 Lớp — {_display_name(best_model)}")

    for r in range(4):
        for c in range(4):
            pct = cm_norm[r, c]
            cnt = cm[r, c]
            txt_color = "#FFFFFF" if pct >= 55.0 else "#0F172A"
            ax1.text(
                c,
                r,
                f"{pct:.1f}%\n({cnt:,})",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9.2,
                fontweight="bold" if r == c else "normal",
            )
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Tỷ lệ theo hàng (%)", fontsize=9)

    if ax2 is not None and error_analysis is not None:
        tax = error_analysis["error_taxonomy"]
        tier_reps = error_analysis.get("tier_representatives", {})
        rep_models = [
            tier_reps[k]
            for k in ("tier1_classical", "tier2_bilstm", "tier3_transformer")
            if tier_reps.get(k) and tier_reps[k] in tax
        ]
        if not rep_models:
            rep_models = list(tax.keys())[:3]

        err_keys = [
            ("false_negative_aspect", "Bỏ sót Khía cạnh\n(AD FN)", "#EF4444"),
            ("false_positive_aspect", "Dự đoán thừa\n(AD FP)", "#F97316"),
            ("neutral_confusion", "Nhầm lớp Neutral\n(Neu ↔ Pos/Neg)", "#F59E0B"),
            ("polarity_flip_pos_neg", "Đảo ngược Cực tính\n(Pos ↔ Neg)", "#7C3AED"),
        ]
        x = np.arange(len(rep_models))
        bottom = np.zeros(len(rep_models))

        for ek, elbl, col in err_keys:
            counts = np.array([tax[m]["counts"][ek] for m in rep_models], dtype=np.float64)
            ax2.bar(x, counts, bottom=bottom, width=0.52, label=elbl, color=col)
            for idx, c_val in enumerate(counts):
                if c_val >= max(tax[rep_models[idx]]["total_cell_errors"] * 0.035, 15):
                    ax2.text(
                        idx,
                        bottom[idx] + c_val / 2.0,
                        f"{int(c_val):,}",
                        ha="center",
                        va="center",
                        color="#FFFFFF",
                        fontsize=8.8,
                        fontweight="bold",
                    )
            bottom += counts

        for idx, tot in enumerate(bottom):
            ax2.text(
                idx,
                tot + max(bottom.max() * 0.02, 5),
                f"Tổng: {int(tot):,}",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color="#0F172A",
            )

        ax2.set_xticks(x)
        ax2.set_xticklabels([_display_name(m) for m in rep_models], fontweight="bold")
        ax2.set_ylabel("Số lỗi trên từng cặp (Review, Aspect)")
        ax2.set_ylim(0, max(bottom.max(), 1) * 1.18)
        ax2.set_title("(B) Phân rã Loại Lỗi ABSA qua 3 Tầng Mô hình")
        _style_axes(ax2, grid_axis="y")
        ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Phân tích Nhầm lẫn Cực tính & Phân loại Lỗi Chi tiết trên Tập Test UIT-ViSFD",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def generate_all_figures(
    comparison_summary: Dict[str, Any],
    error_analysis: Optional[Dict[str, Any]] = None,
    classical_ablation: Optional[Any] = None,
    data_processed_dir: Union[str, Path] = DATA_PROCESSED_DIR,
    figures_dir: Union[str, Path] = FIGURES_DIR,
) -> Dict[str, str]:
    """Generate all 6 publication-grade academic plots and return saved file paths."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}

    saved["eda_aspect_polarity_dist"] = str(
        plot_eda_aspect_polarity_dist(
            data_processed_dir=data_processed_dir,
            output_path=fig_dir / "eda_aspect_polarity_dist.png",
        )
    )
    saved["model_comparison_bar"] = str(
        plot_model_comparison_bar(
            comparison_summary=comparison_summary,
            output_path=fig_dir / "model_comparison_bar.png",
        )
    )
    saved["per_aspect_f1_heatmap"] = str(
        plot_per_aspect_f1_heatmap(
            comparison_summary=comparison_summary,
            output_path=fig_dir / "per_aspect_f1_heatmap.png",
        )
    )
    saved["ablation_study"] = str(
        plot_ablation_study(
            comparison_summary=comparison_summary,
            classical_ablation=classical_ablation,
            output_path=fig_dir / "ablation_study.png",
        )
    )
    if error_analysis is not None:
        saved["linguistic_error_slices"] = str(
            plot_linguistic_error_slices(
                error_analysis=error_analysis,
                output_path=fig_dir / "linguistic_error_slices.png",
            )
        )
    saved["confusion_matrix_best"] = str(
        plot_confusion_matrix_best(
            comparison_summary=comparison_summary,
            error_analysis=error_analysis,
            output_path=fig_dir / "confusion_matrix_best.png",
        )
    )
    return saved
