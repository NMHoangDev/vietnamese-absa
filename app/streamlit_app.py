"""Interactive 4-Tab Academic Streamlit Demo for Vietnamese ABSA (UIT-ViSFD).

Run from project root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components import (
    ASPECT_ICONS,
    CHALLENGE_PRESETS,
    build_ablation_chart,
    build_attention_comparison_chart,
    build_confusion_matrix_chart,
    build_linguistic_slices_chart,
    build_overall_benchmark_chart,
    build_per_aspect_heatmap,
    build_tfidf_features_chart,
    format_aspect_display,
    inject_custom_css,
    render_cross_tier_matrix,
    render_error_example_card,
    render_hero_header,
    render_html,
    render_preprocessing_inspector,
    render_tier_card,
    render_token_attention_heatmap,
)
from src.inference.predictor import (
    ASPECTS,
    METRICS_DIR,
    MODELS_DIR,
    MODEL_REGISTRY,
    UnifiedABSAPredictor,
)

try:
    from src.config import ASPECT_VI_NAMES, DATA_PROCESSED_DIR  # type: ignore
except Exception:
    DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
    ASPECT_VI_NAMES = {a: a for a in ASPECTS}


# ---------------------------------------------------------------------------
# Page Config & Cached Resources
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Vietnamese ABSA · UIT-ViSFD 3-Tier Pure-NLP Demo",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Đang khởi tạo bộ suy luận đa tầng (UnifiedABSAPredictor)...")
def get_predictor() -> UnifiedABSAPredictor:
    return UnifiedABSAPredictor(models_dir=MODELS_DIR, lazy=True)


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _pretty_model_name(model_key: str) -> str:
    if model_key in MODEL_REGISTRY:
        return str(MODEL_REGISTRY[model_key]["display_name"])
    return model_key.replace("_", " ").title()


def _infer_tier_label(model_key: str, raw_tier: Optional[Any] = None) -> str:
    if raw_tier:
        return str(raw_tier)
    if model_key in MODEL_REGISTRY:
        t = MODEL_REGISTRY[model_key]["tier"]
        return {
            1: "Tier 1 · Classical",
            2: "Tier 2 · BiLSTM",
            3: "Tier 3 · Transformer",
        }.get(t, f"Tier {t}")
    low = model_key.lower()
    if any(k in low for k in ("classical", "svm", "logreg")):
        return "Tier 1 · Classical"
    if "bilstm" in low or "lstm" in low:
        return "Tier 2 · BiLSTM"
    if any(k in low for k in ("phobert", "vit5", "xlmr", "transformer")):
        return "Tier 3 · Transformer"
    return "Other"


def load_benchmark_data(metrics_dir: Path) -> Dict[str, Any]:
    """Load real benchmark metrics from comparison_summary.json or individual model JSONs."""
    summary_json = _read_json_safe(metrics_dir / "comparison_summary.json")
    ablation_json = _read_json_safe(metrics_dir / "classical_ablation.json")
    eda_json = _read_json_safe(DATA_PROCESSED_DIR / "eda_stats.json")

    rows: List[Dict[str, Any]] = []
    confusion_matrices: Dict[str, List[List[int]]] = {}
    significance: Dict[str, Any] = {}
    best_model_key: Optional[str] = None

    if summary_json and isinstance(summary_json.get("leaderboard"), list) and summary_json["leaderboard"]:
        best_model_key = summary_json.get("best_model")
        models_blob = summary_json.get("models", {})
        significance = summary_json.get("significance_tests_mcnemar", {}) or {}
        for item in summary_json["leaderboard"]:
            m_key = str(item.get("model_name", ""))
            m_detail = models_blob.get(m_key, {}) if isinstance(models_blob, dict) else {}
            per_aspect = m_detail.get("per_aspect_joint", {}) if isinstance(m_detail, dict) else {}
            cm = m_detail.get("confusion_matrix_4class") if isinstance(m_detail, dict) else None
            if cm:
                confusion_matrices[m_key] = cm
            rows.append(
                {
                    "model_name": m_key,
                    "display_name": _pretty_model_name(m_key),
                    "tier": _infer_tier_label(m_key, item.get("tier") or m_detail.get("tier")),
                    "ad_micro_f1": float(item.get("ad_micro_f1", 0.0)),
                    "ad_macro_f1": float(item.get("ad_macro_f1", 0.0)),
                    "polarity_macro_f1": float(item.get("polarity_macro_f1", 0.0)),
                    "polarity_accuracy": float(item.get("polarity_accuracy", 0.0)),
                    "polarity_e2e_macro_f1": float(item.get("polarity_e2e_macro_f1", 0.0)),
                    "joint_micro_f1": float(item.get("joint_micro_f1", 0.0)),
                    "joint_macro_f1": float(item.get("joint_macro_f1", 0.0)),
                    "macro_4class_f1": float(item.get("macro_4class_f1", 0.0)),
                    "exact_match_review_ratio": float(item.get("exact_match_review_ratio", 0.0)),
                    "inference_time_ms_per_sample": float(
                        item.get("inference_time_ms_per_sample", 0.0)
                    ),
                    "per_aspect_joint": per_aspect,
                }
            )
    elif metrics_dir.exists():
        # Fallback: aggregate individual *_test_metrics.json or *_metrics.json files
        seen_models: set[str] = set()
        candidates = sorted(metrics_dir.glob("*_test_metrics.json")) + sorted(
            metrics_dir.glob("*_metrics.json")
        )
        for path in candidates:
            if "ablation" in path.name or "dev_metrics" in path.name:
                continue
            payload = _read_json_safe(path)
            if not payload:
                continue
            m_key = str(payload.get("model_name") or path.stem.replace("_test_metrics", "").replace("_metrics", ""))
            if m_key in seen_models:
                continue
            metrics_block = payload.get("metrics") or payload.get("test_metrics") or {}
            if not isinstance(metrics_block, dict) or not metrics_block:
                continue
            summary = metrics_block.get("summary") or payload.get("test_summary") or {}
            if not summary:
                continue
            seen_models.add(m_key)
            extra = payload.get("extra", {}) if isinstance(payload.get("extra"), dict) else {}
            lat = extra.get(
                "inference_time_ms_per_sample",
                payload.get("inference_time_ms_per_sample_test", 0.0),
            )
            cm = metrics_block.get("confusion_matrix_4class")
            if cm:
                confusion_matrices[m_key] = cm
            rows.append(
                {
                    "model_name": m_key,
                    "display_name": _pretty_model_name(m_key),
                    "tier": _infer_tier_label(m_key, payload.get("tier")),
                    "ad_micro_f1": float(summary.get("ad_micro_f1", 0.0)),
                    "ad_macro_f1": float(summary.get("ad_macro_f1", 0.0)),
                    "polarity_macro_f1": float(summary.get("polarity_macro_f1", 0.0)),
                    "polarity_accuracy": float(summary.get("polarity_accuracy", 0.0)),
                    "polarity_e2e_macro_f1": float(summary.get("polarity_e2e_macro_f1", 0.0)),
                    "joint_micro_f1": float(summary.get("joint_micro_f1", 0.0)),
                    "joint_macro_f1": float(summary.get("joint_macro_f1", 0.0)),
                    "macro_4class_f1": float(summary.get("macro_4class_f1", 0.0)),
                    "exact_match_review_ratio": float(summary.get("exact_match_review_ratio", 0.0)),
                    "inference_time_ms_per_sample": float(lat or 0.0),
                    "per_aspect_joint": metrics_block.get("per_aspect_joint", {}),
                }
            )
        rows.sort(key=lambda r: r["joint_micro_f1"], reverse=True)
        if rows:
            best_model_key = rows[0]["model_name"]

    return {
        "rows": rows,
        "best_model": best_model_key,
        "confusion_matrices": confusion_matrices,
        "significance": significance,
        "ablation": ablation_json,
        "eda": eda_json,
        "has_comparison_summary": summary_json is not None,
    }


def load_error_analysis_data(metrics_dir: Path) -> Optional[Dict[str, Any]]:
    return _read_json_safe(metrics_dir / "error_analysis.json")


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
def render_sidebar(predictor: UnifiedABSAPredictor) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    model_status = predictor.available_models()

    with st.sidebar:
        st.markdown("### 🎛️ Điều khiển hệ thống")
        st.caption(
            "Quản lý các checkpoint mô hình đã huấn luyện tại `outputs/models/` "
            "và chọn mô hình so sánh trực tiếp."
        )

        if st.button("🔄 Tải lại danh sách checkpoint", width="stretch"):
            st.cache_resource.clear()
            predictor.reload_available_models()
            st.rerun()

        st.markdown("#### Trạng thái 3 Tầng mô hình")
        for key in (
            "classical_svm",
            "classical_logreg",
            "bilstm_attention",
            "bilstm_maxpool",
            "phobert_multitask",
            "phobert_vanilla",
            "vit5_seq2seq",
        ):
            info = model_status.get(key)
            if not info:
                continue
            is_ready = info["exists"]
            if not info.get("primary") and not is_ready and key not in ("classical_logreg",):
                continue
            badge = "🟢" if is_ready else "🟡"
            st.markdown(
                f"{badge} **{info['short_name']}** "
                f"<span style='font-size:0.76rem;color:#64748B;'>({'Sẵn sàng' if is_ready else 'Đang chờ'})</span>",
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("#### Mô hình hiển thị ở Tab 1 & 2")
        tier1_choice = st.radio(
            "Biến thể Tầng 1 (Classical)",
            options=["classical_svm", "classical_logreg", "both"],
            format_func=lambda x: {
                "classical_svm": "SVM 2-Stage (Chính)",
                "classical_logreg": "Logistic Regression 2-Stage",
                "both": "Cả SVM + Logistic Regression",
            }[x],
            index=0,
        )

        extra_available = [
            k
            for k in ("bilstm_maxpool", "phobert_vanilla", "vit5_seq2seq")
            if model_status.get(k, {}).get("exists")
        ]
        selected_extras: List[str] = []
        if extra_available:
            selected_extras = st.multiselect(
                "Thêm mô hình Ablation / Seq2Seq",
                options=extra_available,
                format_func=lambda k: model_status[k]["short_name"],
            )

        selected_keys: List[str] = []
        if tier1_choice == "both":
            selected_keys.extend(["classical_svm", "classical_logreg"])
        else:
            selected_keys.append(tier1_choice)
        selected_keys.extend(["bilstm_attention", "phobert_multitask"])
        selected_keys.extend(selected_extras)

        st.divider()
        st.markdown("#### 📘 Hợp đồng nhãn UIT-ViSFD")
        st.markdown(
            """
            - **10 khía cạnh**: `BATTERY`, `CAMERA`, `DESIGN`, `FEATURES`, `GENERAL`, `PERFORMANCE`, `PRICE`, `SCREEN`, `SER&ACC`, `STORAGE`
            - **4 nhãn cực tính**:
              - `0` · **None** (Không đề cập)
              - `1` · **Negative** (Tiêu cực)
              - `2` · **Neutral** (Trung lập)
              - `3` · **Positive** (Tích cực)
            """
        )

    return selected_keys, model_status


# ---------------------------------------------------------------------------
# Tab 1: Live 3-Tier Comparison
# ---------------------------------------------------------------------------
def render_tab_live_comparison(
    predictor: UnifiedABSAPredictor,
    selected_models: List[str],
) -> Optional[Dict[str, Any]]:
    """Render Tab 1 and return the latest prediction bundle for reuse in Tab 2."""
    if "review_input" not in st.session_state:
        st.session_state["review_input"] = CHALLENGE_PRESETS[0]["text"]
    if "active_preset_hint" not in st.session_state:
        st.session_state["active_preset_hint"] = (
            f"{CHALLENGE_PRESETS[0]['title']} — {CHALLENGE_PRESETS[0]['hint']}"
        )

    def _apply_preset(preset_text: str, title: str, hint: str) -> None:
        st.session_state["review_input"] = preset_text
        st.session_state["active_preset_hint"] = f"{title} — {hint}"

    st.markdown("#### ✍️ Nhập câu đánh giá điện thoại tiếng Việt hoặc chọn 1 trong 6 tình huống thử thách NLP")

    # 6 One-click linguistic challenge presets (2 rows x 3 columns)
    row1 = st.columns(3)
    row2 = st.columns(3)
    for idx, preset in enumerate(CHALLENGE_PRESETS):
        col = row1[idx] if idx < 3 else row2[idx - 3]
        with col:
            st.button(
                preset["title"],
                key=f"preset_btn_{preset['id']}",
                help=preset["hint"],
                width="stretch",
                on_click=_apply_preset,
                args=(preset["text"], preset["title"], preset["hint"]),
            )

    if st.session_state.get("active_preset_hint"):
        st.caption(f"🎯 **Gợi ý tình huống:** {st.session_state['active_preset_hint']}")

    review_text = st.text_area(
        "Nội dung đánh giá tiếng Việt",
        key="review_input",
        height=95,
        placeholder="Ví dụ: Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ...",
        label_visibility="collapsed",
    )

    c_btn, c_info = st.columns([1.2, 3.8])
    with c_btn:
        run_clicked = st.button("🚀 Phân tích 3 Tầng NLP", type="primary", width="stretch")
    with c_info:
        st.caption(
            "Hệ thống tự động chạy toàn bộ chuỗi tiền xử lý tiếng Việt (`NFC → Thanh điệu → Teencode/Emoji → pyvi`) "
            "và so sánh trực tiếp đầu ra + độ trễ của cả 3 tầng."
        )

    text_clean = (review_text or "").strip()
    if not text_clean:
        st.warning("Vui lòng nhập một câu đánh giá tiếng Việt hoặc bấm chọn một preset phía trên.")
        return None

    # Auto-run on first load / preset change / button click and cache in session_state
    cache_sig = (text_clean, tuple(selected_models))
    if run_clicked or st.session_state.get("last_pred_sig") != cache_sig:
        with st.spinner("Đang chạy tiền xử lý Pure-NLP và suy luận 3 tầng mô hình..."):
            result = predictor.predict_all(text_clean, model_keys=selected_models)
        st.session_state["last_pred_sig"] = cache_sig
        st.session_state["last_pred_result"] = result
    else:
        result = st.session_state["last_pred_result"]

    # 1. Live NLP Preprocessing Pipeline Inspector
    render_preprocessing_inspector(result["preprocessing"])

    # 2. Side-by-Side Comparison Cards for Tier 1, Tier 2, Tier 3
    st.markdown("#### 🧩 Kết quả dự đoán trực tiếp theo từng Tầng mô hình")
    models_out = result["models"]
    primary_three = selected_models[:3]
    extra_models = selected_models[3:]

    cols = st.columns(len(primary_three))
    for col, m_key in zip(cols, primary_three):
        with col:
            render_tier_card(models_out[m_key])

    if extra_models:
        st.markdown("##### Mô hình bổ sung (Baseline / Ablation / Seq2Seq)")
        extra_cols = st.columns(len(extra_models))
        for col, m_key in zip(extra_cols, extra_models):
            with col:
                render_tier_card(models_out[m_key])

    # 3. Cross-Tier Consensus & Disagreement Matrix
    render_cross_tier_matrix(models_out, selected_models, result.get("consensus", {}))

    return result


# ---------------------------------------------------------------------------
# Tab 2: Attention Heatmap & Model Interpretability
# ---------------------------------------------------------------------------
def render_tab_interpretability(
    pred_result: Optional[Dict[str, Any]],
    selected_models: List[str],
) -> None:
    st.markdown("#### 🔍 Trực quan hóa Attention (BiLSTM & PhoBERT) & Đặc trưng TF-IDF (SVM/LogReg)")
    if not pred_result:
        st.info("Hãy nhập một câu đánh giá ở **Tab 1** trước để xem bản đồ giải thích mô hình.")
        return

    render_html(
        f"""
        <div class="absa-card" style="padding:0.75rem 1rem;">
            <span style="font-size:0.76rem;font-weight:700;text-transform:uppercase;color:#64748B;">Câu đang giải thích:</span>
            <div style="font-size:1.0rem;font-weight:600;color:#0F172A;margin-top:0.2rem;">
                “{pred_result['text']}”
            </div>
        </div>
        """
    )

    models_out = pred_result["models"]
    consensus = pred_result.get("consensus", {})
    detected_any = [asp for asp in ASPECTS if consensus.get(asp, {}).get("any_active")]

    selector_options = ["__ALL_DETECTED__"] + list(ASPECTS)
    selected_opt = st.selectbox(
        "Chọn khía cạnh cần trực quan hóa Attention & Đặc trưng",
        options=selector_options,
        format_func=lambda opt: (
            f"📌 Tất cả khía cạnh được phát hiện ({len(detected_any)} khía cạnh)"
            if opt == "__ALL_DETECTED__"
            else format_aspect_display(opt)
        ),
    )

    if selected_opt == "__ALL_DETECTED__":
        target_aspects = detected_any if detected_any else ["BATTERY", "CAMERA", "SCREEN"]
        if not detected_any:
            st.caption("Không có khía cạnh nào được phát hiện ở câu hiện tại — hiển thị mặc định 3 khía cạnh tiêu biểu.")
    else:
        target_aspects = [selected_opt]

    # Separate neural attention models and classical TF-IDF models
    neural_keys = [
        k
        for k in selected_models
        if models_out.get(k, {}).get("status") == "ok"
        and models_out[k]["interpretability"].get("type") == "token_attention"
    ]
    classical_keys = [
        k
        for k in selected_models
        if models_out.get(k, {}).get("status") == "ok"
        and models_out[k]["interpretability"].get("type") == "tfidf_features"
    ]

    if not neural_keys and not classical_keys:
        st.warning(
            "Chưa có checkpoint mô hình nào sẵn sàng trong `outputs/models/` để trích xuất trọng số Attention hoặc TF-IDF. "
            "Khi quá trình huấn luyện hoàn tất, hãy bấm **🔄 Tải lại danh sách checkpoint** ở thanh bên trái."
        )
        return

    # Section A: Neural Token Attention Heatmaps (BiLSTM + PhoBERT)
    st.markdown("##### 🎯 1. Bản đồ nhiệt Token Attention theo Khía cạnh (BiLSTM+Attention vs PhoBERT Multi-Task)")
    st.caption(
        "Độ đậm màu nền tỷ lệ thuận với trọng số Attention chuẩn hóa (`∑α = 1.0`). "
        "Di chuột vào từng token để xem giá trị chính xác — chứng minh mô hình nhìn đúng cụm từ của từng khía cạnh "
        "(vd: `pin trâu` cho `BATTERY` và `camera chụp đêm quá tệ` cho `CAMERA`)."
    )

    if not neural_keys:
        st.info("Chưa có checkpoint Tier 2 (`bilstm_attention`) hoặc Tier 3 (`phobert_multitask`) để vẽ Attention Heatmap.")
    else:
        for asp in target_aspects:
            if len(neural_keys) >= 2:
                cols = st.columns(2)
                for idx, m_key in enumerate(neural_keys[:2]):
                    m_res = models_out[m_key]
                    interp = m_res["interpretability"]
                    pred = m_res["predictions"][asp]
                    with cols[idx]:
                        render_token_attention_heatmap(
                            tokens=interp.get("tokens", []),
                            weights=interp.get("attention_weights", {}).get(asp, []),
                            aspect=asp,
                            label=pred["label"],
                            confidence=pred["confidence"],
                            model_display=m_res["display_name"],
                            tier=m_res["tier"],
                        )
                # Grouped Plotly bar chart if only 1 aspect selected and tokens match
                if len(target_aspects) == 1:
                    m_a = models_out[neural_keys[0]]
                    m_b = models_out[neural_keys[1]]
                    fig_cmp = build_attention_comparison_chart(
                        tokens_a=m_a["interpretability"].get("tokens", []),
                        weights_a=m_a["interpretability"].get("attention_weights", {}).get(asp, []),
                        name_a=m_a["short_name"],
                        tokens_b=m_b["interpretability"].get("tokens", []),
                        weights_b=m_b["interpretability"].get("attention_weights", {}).get(asp, []),
                        name_b=m_b["short_name"],
                        aspect=asp,
                    )
                    if fig_cmp is not None:
                        st.plotly_chart(fig_cmp, width="stretch")
            else:
                m_res = models_out[neural_keys[0]]
                interp = m_res["interpretability"]
                pred = m_res["predictions"][asp]
                render_token_attention_heatmap(
                    tokens=interp.get("tokens", []),
                    weights=interp.get("attention_weights", {}).get(asp, []),
                    aspect=asp,
                    label=pred["label"],
                    confidence=pred["confidence"],
                    model_display=m_res["display_name"],
                    tier=m_res["tier"],
                )

    st.divider()

    # Section B: Classical TF-IDF Top Contributing N-grams
    st.markdown("##### 📊 2. Đặc trưng TF-IDF N-gram & Ngôn ngữ học đóng góp cao nhất (Tier 1 Classical SVM / LogReg)")
    st.caption(
        "Trích xuất đóng góp tuyến tính chính xác `x_j · w_j` từ cả Stage 1 (Phát hiện khía cạnh) và Stage 2 (Phân loại cực tính) "
        "trên Word TF-IDF `(1,2)`, Char-wb TF-IDF `(3,5)` và đặc trưng từ vựng tiếng Việt."
    )

    if not classical_keys:
        st.info("Chưa có checkpoint Tier 1 (`classical_svm` / `classical_logreg`) được tải.")
    else:
        chosen_cls = (
            classical_keys[0]
            if len(classical_keys) == 1
            else st.radio(
                "Chọn mô hình Classical để giải thích TF-IDF",
                options=classical_keys,
                format_func=lambda k: models_out[k]["display_name"],
                horizontal=True,
            )
        )
        cls_res = models_out[chosen_cls]
        top_feats_map = cls_res["interpretability"].get("top_features", {})
        for asp in target_aspects:
            feats = top_feats_map.get(asp, [])
            pred = cls_res["predictions"][asp]
            if feats:
                fig_tfidf = build_tfidf_features_chart(
                    features=feats,
                    aspect=asp,
                    label=pred["label"],
                    model_name=cls_res["short_name"],
                )
                if fig_tfidf is not None:
                    st.plotly_chart(fig_tfidf, width="stretch")
                with st.expander(f"Chi tiết trọng số Stage 1 (AD) & Stage 2 (Polarity) — {asp}"):
                    st.dataframe(feats, width="stretch", hide_index=True)
            else:
                st.caption(f"Không có đặc trưng TF-IDF khác 0 nổi bật cho khía cạnh `{asp}`.")


# ---------------------------------------------------------------------------
# Tab 3: Benchmark Dashboard & Ablation Study
# ---------------------------------------------------------------------------
def render_tab_benchmark_dashboard() -> None:
    st.markdown("#### 📈 Bảng tổng kết Thực nghiệm & Nghiên cứu Ablation (UIT-ViSFD Test Set)")
    bench = load_benchmark_data(METRICS_DIR)
    rows = bench["rows"]
    eda = bench["eda"]
    ablation = bench["ablation"]

    # Optional Dataset EDA KPI Row
    if eda:
        splits = eda.get("splits") or eda.get("split_counts") or {}

        def _split_count(val: Any) -> int:
            if isinstance(val, dict):
                return int(val.get("count", val.get("num_samples", 0)))
            try:
                return int(val)
            except Exception:
                return 0

        tr_cnt = _split_count(splits.get("train", 0))
        dv_cnt = _split_count(splits.get("dev", 0))
        ts_cnt = _split_count(splits.get("test", 0))
        total_n = int(eda.get("total_samples") or (tr_cnt + dv_cnt + ts_cnt))
        ling = eda.get("linguistic_phenomena") or {}
        render_html(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Bộ dữ liệu UIT-ViSFD</div>
                    <div class="kpi-value">{total_n:,}</div>
                    <div class="kpi-sub">Đánh giá smartphone tiếng Việt (0% rò rỉ)</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Phân chia Train / Dev / Test</div>
                    <div class="kpi-value" style="font-size:1.12rem;">{tr_cnt:,} / {dv_cnt:,} / {ts_cnt:,}</div>
                    <div class="kpi-sub">Tỷ lệ chuẩn 70% / 10% / 20%</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Thách thức Ngôn ngữ học</div>
                    <div class="kpi-value" style="font-size:1.05rem;">{ling.get('teencode_pct', 0):.1f}% Teencode</div>
                    <div class="kpi-sub">Phủ định {ling.get('negation_pct', 0):.1f}% · Tương phản {ling.get('contrast_pct', 0):.1f}%</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Mô hình đã đánh giá</div>
                    <div class="kpi-value">{len(rows)}</div>
                    <div class="kpi-sub">Tự động đọc từ <code>outputs/metrics/</code></div>
                </div>
            </div>
            """
        )

        asp_dist = eda.get("aspect_distribution")
        if isinstance(asp_dist, dict) and asp_dist:
            with st.expander("📊 Khám phá phân bố 10 Khía cạnh × Cực tính của tập dữ liệu UIT-ViSFD (EDA)", expanded=not bool(rows)):
                fig_eda = go.Figure()
                x_asps = [f"{a}<br>({ASPECT_VI_NAMES.get(a, a)})" for a in ASPECTS]
                for pol, color in (("Positive", "#10B981"), ("Neutral", "#F59E0B"), ("Negative", "#EF4444")):
                    vals = [int(asp_dist.get(a, {}).get("total", {}).get(pol, 0)) for a in ASPECTS]
                    fig_eda.add_trace(
                        go.Bar(name=pol, x=x_asps, y=vals, marker_color=color, text=vals, textposition="inside")
                    )
                fig_eda.update_layout(
                    barmode="stack",
                    title="Phân bố số lượt đề cập theo 10 Khía cạnh & 3 Cực tính (Toàn bộ 11,122 đánh giá UIT-ViSFD)",
                    yaxis_title="Số lượt đề cập",
                    height=370,
                    margin=dict(l=45, r=20, t=48, b=65),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FFFFFF",
                )
                st.plotly_chart(fig_eda, width="stretch")

    if not rows:
        st.info(
            "⏳ Chưa tìm thấy file kết quả benchmark trong `outputs/metrics/` "
            "(ví dụ: `comparison_summary.json` hoặc `*_test_metrics.json`). "
            "Khi các tầng huấn luyện & `scripts/evaluate_all.py` hoàn tất, toàn bộ biểu đồ Plotly sẽ tự động hiển thị tại đây."
        )
        return

    # Best Model Highlight KPIs
    best_row = rows[0]
    render_html(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card" style="border-left:4px solid #4338CA;">
                <div class="kpi-label">🏆 Mô hình tốt nhất</div>
                <div class="kpi-value" style="font-size:1.12rem;color:#3730A3;">{best_row['display_name']}</div>
                <div class="kpi-sub">{best_row['tier']}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Joint Micro-F1 (Chính)</div>
                <div class="kpi-value" style="color:#4338CA;">{best_row['joint_micro_f1']*100:.2f}%</div>
                <div class="kpi-sub">Joint Macro-F1: {best_row['joint_macro_f1']*100:.2f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Aspect Detection Micro-F1</div>
                <div class="kpi-value" style="color:#0369A1;">{best_row['ad_micro_f1']*100:.2f}%</div>
                <div class="kpi-sub">AD Macro-F1: {best_row['ad_macro_f1']*100:.2f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Polarity Macro-F1</div>
                <div class="kpi-value" style="color:#047857;">{best_row['polarity_macro_f1']*100:.2f}%</div>
                <div class="kpi-sub">Exact Review Match: {best_row['exact_match_review_ratio']*100:.2f}%</div>
            </div>
        </div>
        """
    )

    # 1. Overall Metrics Bar Chart + Leaderboard Table
    st.plotly_chart(build_overall_benchmark_chart(rows), width="stretch")

    table_data = []
    for r in rows:
        table_data.append(
            {
                "Mô hình": r["display_name"],
                "Tầng": r["tier"],
                "AD Micro-F1 (%)": round(r["ad_micro_f1"] * 100, 2),
                "AD Macro-F1 (%)": round(r["ad_macro_f1"] * 100, 2),
                "Polarity Macro-F1 (%)": round(r["polarity_macro_f1"] * 100, 2),
                "Joint Micro-F1 (%)": round(r["joint_micro_f1"] * 100, 2),
                "Joint Macro-F1 (%)": round(r["joint_macro_f1"] * 100, 2),
                "4-Class Macro-F1 (%)": round(r["macro_4class_f1"] * 100, 2),
                "Exact Match (%)": round(r["exact_match_review_ratio"] * 100, 2),
                "Latency (ms/sample)": round(r["inference_time_ms_per_sample"], 2),
            }
        )
    st.dataframe(table_data, width="stretch", hide_index=True)

    # 2. 10-Aspect Joint F1 Interactive Heatmap
    if any(r.get("per_aspect_joint") for r in rows):
        st.plotly_chart(build_per_aspect_heatmap(rows), width="stretch")

    # 3. Preprocessing & Architecture Ablation Studies
    st.markdown("##### 🧪 Nghiên cứu Ablation (Tiền xử lý Pure-NLP & Tiến hóa Kiến trúc)")
    ab_col1, ab_col2 = st.columns(2)

    with ab_col1:
        if ablation and isinstance(ablation.get("steps"), list) and ablation["steps"]:
            prep_rows = []
            for s in ablation["steps"]:
                ts = s.get("test_summary") or s.get("dev_summary") or {}
                prep_rows.append(
                    {
                        "name": f"B{s.get('step', '')}: {s.get('name', '')}",
                        "ad_micro_f1": float(ts.get("ad_micro_f1", 0.0)),
                        "polarity_macro_f1": float(ts.get("polarity_macro_f1", 0.0)),
                        "joint_micro_f1": float(ts.get("joint_micro_f1", 0.0)),
                        "joint_macro_f1": float(ts.get("joint_macro_f1", 0.0)),
                    }
                )
            st.plotly_chart(
                build_ablation_chart(
                    prep_rows,
                    "Ablation 1: Tiền xử lý tiếng Việt & Đặc trưng Classical (5 bước)",
                ),
                width="stretch",
            )
        else:
            st.info("Chưa có file `outputs/metrics/classical_ablation.json`.")

    with ab_col2:
        # Architecture ablation compiled directly from measured test rows
        arch_order = [
            "classical_logreg",
            "classical_svm",
            "bilstm_maxpool",
            "bilstm_attention",
            "phobert_vanilla",
            "phobert_multitask",
            "vit5_seq2seq",
        ]
        by_key = {r["model_name"]: r for r in rows}
        arch_rows = []
        for k in arch_order:
            if k in by_key:
                r = by_key[k]
                arch_rows.append(
                    {
                        "name": MODEL_REGISTRY.get(k, {}).get("short_name", k),
                        "ad_micro_f1": r["ad_micro_f1"],
                        "polarity_macro_f1": r["polarity_macro_f1"],
                        "joint_micro_f1": r["joint_micro_f1"],
                        "joint_macro_f1": r["joint_macro_f1"],
                    }
                )
        if arch_rows:
            st.plotly_chart(
                build_ablation_chart(
                    arch_rows,
                    "Ablation 2: Tiến hóa Kiến trúc (MaxPool vs Aspect-Attn · Vanilla vs Multi-Task)",
                ),
                width="stretch",
            )

    # 4. Confusion Matrix + Statistical Significance (McNemar's Test)
    cm_map = bench["confusion_matrices"]
    sig_map = bench["significance"]
    if cm_map or sig_map:
        c_left, c_right = st.columns([1.15, 1.0])
        with c_left:
            if cm_map:
                cm_model = st.selectbox(
                    "Chọn mô hình xem Ma trận nhầm lẫn 4×4",
                    options=list(cm_map.keys()),
                    index=0,
                    format_func=_pretty_model_name,
                )
                st.plotly_chart(
                    build_confusion_matrix_chart(
                        cm_map[cm_model],
                        f"Ma trận nhầm lẫn 4 lớp — {_pretty_model_name(cm_model)}",
                    ),
                    width="stretch",
                )
        with c_right:
            if sig_map:
                st.markdown("##### 📐 Kiểm định ý nghĩa thống kê (McNemar's Test)")
                sig_rows = []
                for pair_key, res in sig_map.items():
                    if not isinstance(res, dict):
                        continue
                    p_val = float(res.get("p_value", 1.0))
                    sig_rows.append(
                        {
                            "Cặp so sánh": pair_key.replace("__vs__", " vs "),
                            "χ²": round(float(res.get("statistic", 0.0)), 2),
                            "p-value": f"{p_val:.4e}" if p_val < 0.001 else f"{p_val:.4f}",
                            "Ý nghĩa (p<0.05)": "✅ Có" if res.get("significant_05") else "❌ Không",
                            "Mô hình trội hơn": str(res.get("better_model", "")),
                        }
                    )
                st.dataframe(sig_rows, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Tab 4: Linguistic Error Analysis Explorer
# ---------------------------------------------------------------------------
def render_tab_error_analysis() -> None:
    st.markdown("#### 🔎 Khám phá & Phân tích Lỗi Ngôn ngữ học (UIT-ViSFD Test Set)")
    err_data = load_error_analysis_data(METRICS_DIR)

    if not err_data:
        st.info(
            "⏳ Chưa tìm thấy tệp `outputs/metrics/error_analysis.json`. "
            "Khi các tầng hoàn thành huấn luyện và `scripts/evaluate_all.py` chạy xong, "
            "bạn có thể lọc lỗi trực tiếp theo hiện tượng ngôn ngữ học (tương phản, phủ định, teencode, đa khía cạnh, khía cạnh hiếm) tại đây."
        )
        return

    slice_labels_vi: Dict[str, str] = err_data.get("slice_labels_vi", {})
    slice_stats: Dict[str, Dict[str, Any]] = err_data.get("slice_stats", {})
    slice_metrics: Dict[str, Dict[str, Dict[str, Any]]] = err_data.get("slice_metrics", {})
    error_taxonomy: Dict[str, Dict[str, Any]] = err_data.get("error_taxonomy", {})
    models_list: List[str] = err_data.get("models", [])

    # 1. Linguistic Slices Joint Micro-F1 Chart
    display_slices = [
        s
        for s in (
            "all",
            "contrasting_clauses",
            "contrasting_mixed_polarity",
            "negation",
            "multi_aspect_high",
            "teencode_heavy",
            "rare_aspects",
            "frequent_aspects",
        )
        if s in slice_metrics
    ]
    if display_slices and models_list:
        short_slice_names = [
            f"{slice_labels_vi.get(s, s)} (n={slice_stats.get(s, {}).get('count', 0)})"
            for s in display_slices
        ]
        # Prefer tier representatives if many models exist
        tier_reps = err_data.get("tier_representatives", {})
        rep_models = [
            m
            for m in (
                tier_reps.get("tier1_classical"),
                tier_reps.get("tier2_bilstm"),
                tier_reps.get("tier3_transformer"),
            )
            if m and m in models_list
        ]
        plot_models = rep_models if rep_models else models_list[:4]
        model_scores: Dict[str, List[float]] = {}
        for m in plot_models:
            model_scores[_pretty_model_name(m)] = [
                float(slice_metrics[s].get(m, {}).get("joint_micro_f1", 0.0))
                for s in display_slices
            ]
        st.plotly_chart(
            build_linguistic_slices_chart(short_slice_names, model_scores),
            width="stretch",
        )

    # 2. Error Taxonomy Breakdown across Tiers
    if error_taxonomy:
        st.markdown("##### 🧩 Phân loại nhóm lỗi ABSA (Error Taxonomy)")
        tax_labels = [
            ("false_negative_aspect", "Bỏ sót khía cạnh (FN Aspect)", "#F59E0B"),
            ("false_positive_aspect", "Dự đoán thừa khía cạnh (FP Aspect)", "#38BDF8"),
            ("polarity_flip_pos_neg", "Lật ngược cực tính (Pos ↔ Neg)", "#EF4444"),
            ("neutral_confusion", "Nhầm lẫn lớp Trung lập (Neutral)", "#8B5CF6"),
        ]
        fig_tax = go.Figure()
        m_names_pretty = [_pretty_model_name(m) for m in error_taxonomy.keys()]
        for key, lbl, color in tax_labels:
            counts = [
                int(error_taxonomy[m].get("counts", {}).get(key, 0))
                for m in error_taxonomy.keys()
            ]
            fig_tax.add_trace(
                go.Bar(
                    name=lbl,
                    x=m_names_pretty,
                    y=counts,
                    marker_color=color,
                    text=counts,
                    textposition="inside",
                )
            )
        fig_tax.update_layout(
            barmode="stack",
            title="Phân bố tổng số lỗi theo loại trên tập Test",
            yaxis_title="Số lượng ô (sample, aspect) sai",
            height=340,
            margin=dict(l=45, r=20, t=48, b=55),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_tax, width="stretch")

    st.divider()

    # 3. Interactive Concrete UIT-ViSFD Test Review Explorer
    st.markdown("##### 📋 Trình duyệt mẫu lỗi thực tế trên tập Test UIT-ViSFD (So sánh Gold vs 3 Tầng)")

    examples_by_slice: Dict[str, List[Dict[str, Any]]] = err_data.get("examples_by_slice", {})
    tier_cmp_examples: Dict[str, List[Dict[str, Any]]] = err_data.get("tier_comparison_examples", {})
    all_examples: List[Dict[str, Any]] = err_data.get("misclassified_examples", [])

    bucket_options: List[Tuple[str, str, List[Dict[str, Any]]]] = [
        (
            "contrasting_mixed_polarity",
            "⚡ Tương phản + Cảm xúc trái chiều (Pos & Neg)",
            examples_by_slice.get("contrasting_mixed_polarity", []),
        ),
        (
            "contrasting_clauses",
            "🔀 Mệnh đề tương phản (nhưng / tuy nhiên / mà)",
            examples_by_slice.get("contrasting_clauses", []),
        ),
        (
            "negation",
            "🚫 Phủ định (không / chưa / chẳng / ko)",
            examples_by_slice.get("negation", []),
        ),
        (
            "teencode_heavy",
            "💬 Teencode / Tiếng lóng / Kéo dài ký tự",
            examples_by_slice.get("teencode_heavy", []),
        ),
        (
            "multi_aspect_high",
            "📚 Đa khía cạnh dày đặc (>= 3 khía cạnh)",
            examples_by_slice.get("multi_aspect_high", []),
        ),
        (
            "rare_aspects",
            "💎 Khía cạnh hiếm (STORAGE, SER&ACC)",
            examples_by_slice.get("rare_aspects", []),
        ),
        (
            "tier3_wins_over_tier1",
            "🏆 Tier 3 (PhoBERT) sửa đúng lỗi của Tier 1 (Classical)",
            tier_cmp_examples.get("tier3_wins_over_tier1", []),
        ),
        (
            "tier2_wins_over_tier1",
            "🚀 Tier 2 (BiLSTM+Attn) sửa đúng lỗi của Tier 1",
            tier_cmp_examples.get("tier2_wins_over_tier1", []),
        ),
        (
            "hard_all_tiers_wrong",
            "🔥 Ca khó: Cả 3 tầng đều có sai lệch",
            tier_cmp_examples.get("hard_all_tiers_wrong", []),
        ),
        (
            "polarity_flip_pos_neg",
            "🔄 Lỗi lật ngược cực tính (Pos ↔ Neg)",
            examples_by_slice.get("polarity_flip_pos_neg", []),
        ),
        (
            "neutral_confusion",
            "⚖️ Lỗi nhầm lẫn lớp Trung lập (Neutral)",
            examples_by_slice.get("neutral_confusion", []),
        ),
        (
            "all_misclassified",
            "📑 Tất cả mẫu sai tiêu biểu",
            all_examples,
        ),
    ]

    bucket_map = {k: (lbl, items) for k, lbl, items in bucket_options}
    fc1, fc2, fc3 = st.columns([2.2, 1.8, 0.9])
    with fc1:
        chosen_bucket = st.selectbox(
            "Lọc theo hiện tượng ngôn ngữ học / nhóm so sánh",
            options=[k for k, _, _ in bucket_options],
            format_func=lambda k: f"{bucket_map[k][0]} ({len(bucket_map[k][1])} mẫu)",
        )
    with fc2:
        keyword_filter = st.text_input(
            "Tìm từ khóa trong đánh giá",
            placeholder="vd: camera, pin, bảo hành, nhưng...",
        ).strip().lower()
    with fc3:
        max_show = st.number_input("Số mẫu hiển thị", min_value=3, max_value=30, value=8, step=1)

    filtered = list(bucket_map[chosen_bucket][1])
    if keyword_filter:
        filtered = [
            ex
            for ex in filtered
            if keyword_filter in str(ex.get("text", "")).lower()
            or keyword_filter in str(ex.get("text_norm", "")).lower()
        ]

    if not filtered:
        st.info("Không có mẫu lỗi nào khớp bộ lọc hiện tại. Hãy chọn hiện tượng ngôn ngữ khác hoặc xóa từ khóa tìm kiếm.")
        return

    st.caption(f"Hiển thị **{min(len(filtered), int(max_show))}** / **{len(filtered)}** đánh giá thực tế từ tập Test UIT-ViSFD.")
    for idx, ex in enumerate(filtered[: int(max_show)], start=1):
        # Map model keys in predictions to prettier names for display
        pretty_ex = dict(ex)
        raw_preds = ex.get("predictions", {})
        if isinstance(raw_preds, dict):
            pretty_ex["predictions"] = {
                _pretty_model_name(m_k): m_v for m_k, m_v in raw_preds.items()
            }
        render_error_example_card(pretty_ex, index_num=idx)


# ---------------------------------------------------------------------------
# Main App Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()
    predictor = get_predictor()
    selected_models, model_status = render_sidebar(predictor)
    render_hero_header(model_status, device=predictor.device_label)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🚀 1. Dự đoán & So sánh 3 Tầng",
            "🔥 2. Trực quan hóa Attention & Giải thích",
            "📊 3. Bảng tổng kết & Ablation Study",
            "🔎 4. Phân tích lỗi Ngôn ngữ học",
        ]
    )

    with tab1:
        pred_result = render_tab_live_comparison(predictor, selected_models)

    with tab2:
        render_tab_interpretability(
            pred_result or st.session_state.get("last_pred_result"),
            selected_models,
        )

    with tab3:
        render_tab_benchmark_dashboard()

    with tab4:
        render_tab_error_analysis()


if __name__ == "__main__":
    main()
