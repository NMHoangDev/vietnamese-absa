"""Reusable UI styling, HTML renderers, presets, and Plotly charts for the Vietnamese ABSA demo."""

from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import plotly.graph_objects as go
import streamlit as st

try:
    from src.config import ASPECTS, ASPECT_VI_NAMES, ID_TO_LABEL  # type: ignore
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
    ASPECT_VI_NAMES = {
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
    ID_TO_LABEL = {0: "None", 1: "Negative", 2: "Neutral", 3: "Positive"}


# ---------------------------------------------------------------------------
# Semantic Visual Tokens & Aspect Metadata
# ---------------------------------------------------------------------------
POLARITY_STYLE: Dict[str, Dict[str, str]] = {
    "Positive": {
        "label_vi": "Tích cực",
        "bg": "#ECFDF5",
        "text": "#047857",
        "border": "#6EE7B7",
        "bar": "#10B981",
        "rgb": "16, 185, 129",
        "dot": "#059669",
    },
    "Neutral": {
        "label_vi": "Trung lập",
        "bg": "#FFFBEB",
        "text": "#B45309",
        "border": "#FCD34D",
        "bar": "#F59E0B",
        "rgb": "245, 158, 11",
        "dot": "#D97706",
    },
    "Negative": {
        "label_vi": "Tiêu cực",
        "bg": "#FEF2F2",
        "text": "#B91C1C",
        "border": "#FCA5A5",
        "bar": "#F47B72",
        "rgb": "239, 68, 68",
        "dot": "#DC2626",
    },
    "None": {
        "label_vi": "Không đề cập",
        "bg": "#F8FAFC",
        "text": "#475569",
        "border": "#CBD5E1",
        "bar": "#94A3B8",
        "rgb": "99, 102, 241",
        "dot": "#94A3B8",
    },
}

TIER_COLORS: Dict[int, Dict[str, str]] = {
    1: {"accent": "#475569", "soft": "#F1F5F9", "border": "#CBD5E1", "tag": "Tầng 1 · Classical"},
    2: {"accent": "#0369A1", "soft": "#F0F9FF", "border": "#BAE6FD", "tag": "Tầng 2 · Deep Seq"},
    3: {"accent": "#125B57", "soft": "#E8F5F2", "border": "#B5DCD4", "tag": "Tầng 3 · Transformer"},
}


# ---------------------------------------------------------------------------
# 6 Curated Vietnamese Linguistic Challenge Presets
# ---------------------------------------------------------------------------
CHALLENGE_PRESETS: List[Dict[str, str]] = [
    {
        "id": "contrast",
        "title": "Tương phản",
        "tag": "Contrasting",
        "hint": "Kiểm tra khả năng tách cực tính trái ngược quanh từ 'nhưng'",
        "text": "Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ",
    },
    {
        "id": "negation",
        "title": "Phủ định",
        "tag": "Negation",
        "hint": "Cụm 'không hề nóng' (+) đối lập 'sạc không nhanh' (-)",
        "text": "Máy không hề nóng khi chơi game, nhưng sạc không nhanh như quảng cáo và giá cũng không rẻ",
    },
    {
        "id": "teencode",
        "title": "Teencode",
        "tag": "Teencode/Slang",
        "hint": "Đánh giá pipeline chuẩn hóa đt/cx/đc/okela/nhg/cam/nv/tgdd/ko + emoji",
        "text": "Đt xài cx đc, pin okela lắm nhg cam chụp hơi mờ vs nv tgdd tư vấn ko nhiệt tình lắm 😭",
    },
    {
        "id": "implicit",
        "title": "Hàm ý",
        "tag": "Implicit",
        "hint": "Không nhắc thẳng từ 'giá'/'dịch vụ' nhưng hàm ý PRICE & SER&ACC",
        "text": "Bỏ ra hơn 20 củ mà mới dùng 2 tuần đã lỗi cảm ứng, đem ra bảo hành hẹn tới hẹn lui cả tháng",
    },
    {
        "id": "multi_aspect",
        "title": "Đa khía cạnh",
        "tag": "Multi-Aspect",
        "hint": "Cùng lúc 7 khía cạnh: DESIGN, SCREEN, PERFORMANCE, STORAGE, BATTERY, FEATURES, PRICE",
        "text": "Thiết kế sang trọng, màn hình 120Hz siêu mượt, chip mạnh chơi game mát, bộ nhớ 256GB thoải mái, pin trụ cả ngày, chỉ tiếc loa hơi nhỏ và giá hơi chát",
    },
    {
        "id": "neutral_mixed",
        "title": "Trung lập",
        "tag": "Neutral/Mixed",
        "hint": "Kiểm thử lớp hiếm Neutral ('bình thường', 'tạm ổn', 'vừa đủ')",
        "text": "Sản phẩm ở mức bình thường trong tầm giá, màn hình tạm ổn, pin dùng văn phòng vừa đủ, chụp ảnh ban ngày rõ nhưng không có gì nổi bật",
    },
]


def render_html(markup: str) -> None:
    """Render raw HTML via Streamlit without CommonMark 4-space code-block mangling."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Custom CSS (Academic Research Lab Aesthetic)
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Inject refined academic typography, card layout, sentiment pills, and heatmap styles."""
    render_html(
        """
        <style>
        .project-name {
            display:flex; align-items:center; gap:12px; font-size:1.22rem;
            font-weight:700; letter-spacing:-.03em; padding:0 0 24px;
            border-bottom:1px solid #354460; margin-bottom:6px;
        }
        .project-name small {
            display:block; font-size:.84rem; font-weight:400; color:#BDCCE3;
            letter-spacing:0; margin-top:2px;
        }
        .project-symbol {
            display:flex; align-items:center; justify-content:center; gap:3px;
            height:42px; width:42px; background:#355EDB; border-radius:12px;
        }
        .project-symbol i {width:3px; height:12px; background:white; border-radius:3px}
        .project-symbol i:nth-child(2) {height:25px}
        .project-symbol i:nth-child(3) {height:18px}
        .family {color:#C7D4E8; font-size:.9rem; padding:14px 0; border-top:1px solid #354460}
        .family strong {display:block; color:white; font-size:1rem; margin:5px 0 0 24px}
        .st-key-review_panel {
            background:#fff; border:1px solid #DCE3EF; padding:18px 22px;
            border-radius:16px; box-shadow:0 3px 12px #112D6108; margin-top:8px;
        }
        .st-key-review_panel textarea {font-size:1.1rem; line-height:1.55; padding:14px}
        .st-key-samples button {
            border-radius:20px; padding:4px 12px; min-height:32px;
        }
        .st-key-samples button p {font-size:.9rem}
        .st-key-samples button[kind="secondary"] {background:#F2F5FA; color:#354966; border:1px solid transparent}
        .st-key-samples button:hover {border-color:#3459CD}
        .result-title {
            display:flex; justify-content:space-between; align-items:baseline;
            flex-wrap:wrap; gap:6px; margin:10px 0 14px;
        }
        .result-title strong {font-size:1.3rem; letter-spacing:-.02em}
        .result-title span {color:#50617B; font-size:.94rem}
        .results {border:1px solid #D9E1EE; border-radius:14px; background:white; margin-bottom:16px}
        .results table {border-collapse:collapse; width:100%; white-space:nowrap; font-size:.96rem; margin:0}
        .results .mobile-model {display:none}
        .results th, .results td {padding:16px; border:0; text-align:left; color:#182942}
        .results th {background:#EDF2FA; font-weight:650}
        .results tr + tr, .results tbody {border-top:1px solid #E6EBF3}
        .results small {display:block; color:#536583; font-size:.82rem; font-weight:400; margin-top:3px}
        .results .score {display:inline-flex; align-items:center; gap:8px; font-variant-numeric:tabular-nums;
            font-weight:600; font-size:.9rem; padding:5px 10px; border-radius:7px}
        .results .score span {font-weight:400; border-left:1px solid #16274030; padding-left:8px}
        .results .diff {background:#FFFAEF}
        .results tbody tr:hover {background:#F3F7FF}
        @media(max-width:760px) {
            .st-key-review_panel {padding:12px}
            .results thead {position:absolute; clip-path:inset(50%); width:1px; height:1px; overflow:hidden}
            .results table, .results tbody, .results tr {display:block}
            .results td {display:flex; align-items:center; justify-content:space-between; padding:6px 12px; flex-wrap:wrap}
            .results td:first-child {background:#EDF2FA; padding:10px 12px}
            .results td:last-child {padding-bottom:12px}
            .results .mobile-model {display:block; font-size:.88rem}
        }
        .absa-card, .attn-box, .kpi-card, .absa-table {
            color: #192D35;
            overflow-wrap: anywhere;
        }
        .absa-card-header, .aspect-pred-top, .attn-header {
            flex-wrap: wrap;
        }
        /* Subtle Cards */
        .absa-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.9rem;
        }
        .absa-card-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 0.5rem;
            padding-bottom: 0.65rem;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid #F1F5F9;
        }
        .absa-tier-badge {
            display: inline-block;
            font-size:0.82rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            padding: 0.16rem 0.52rem;
            border-radius: 6px;
            margin-bottom: 0.3rem;
        }
        .absa-card-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
        }
        .absa-card-arch {
            font-size:0.82rem;
            color: #475569;
            margin-top: 0.18rem;
        }
        .absa-latency-pill {
            font-family: 'JetBrains Mono', monospace;
            font-size:0.82rem;
            font-weight: 600;
            padding: 0.2rem 0.52rem;
            border-radius: 6px;
            background: #F1F5F9;
            color: #334155;
            white-space: nowrap;
            border: 1px solid #E2E8F0;
        }

        /* Sentiment Pills */
        .sentiment-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.22rem 0.62rem;
            border-radius: 6px;
            font-size:0.82rem;
            font-weight: 600;
            border: 1px solid transparent;
            line-height: 1.3;
        }
        .sentiment-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            display: inline-block;
        }

        /* Aspect Row inside Tier Card */
        .aspect-pred-row {
            padding: 0.55rem 0.65rem;
            border-radius: 9px;
            border: 1px solid #F1F5F9;
            background: #FAFBFD;
            margin-bottom: 0.5rem;
        }
        .aspect-pred-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.4rem;
            margin-bottom: 0.35rem;
        }
        .aspect-name-label {
            font-size: 0.84rem;
            font-weight: 600;
            color: #1E293B;
        }
        .aspect-code-sub {
            font-family: 'JetBrains Mono', monospace;
            font-size:0.82rem;
            color: #475569;
            margin-left: 0.25rem;
        }
        .conf-bar-track {
            width: 100%;
            height: 6px;
            border-radius: 6px;
            background: #E2E8F0;
            overflow: hidden;
        }
        .conf-bar-fill {
            height: 100%;
            border-radius: 6px;
        }
        .conf-meta-row {
            display: flex;
            justify-content: space-between;
            font-size:0.82rem;
            color: #475569;
            margin-top: 0.24rem;
            font-family: 'JetBrains Mono', monospace;
        }

        /* Pipeline Inspector */
        .pipe-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 0.7rem;
            margin-top: 0.5rem;
        }
        .pipe-stage {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            padding: 0.72rem 0.85rem;
        }
        .pipe-stage-changed {
            background: #F5F7FF;
            border-color: #B5DCD4;
        }
        .pipe-stage-title {
            font-size:0.82rem;
            font-weight: 700;
            color: #334155;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.35rem;
        }
        .pipe-stage-text {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.82rem;
            line-height: 1.55;
            color: #0F172A;
            word-break: break-word;
            background: #FFFFFF;
            padding: 0.48rem 0.6rem;
            border-radius: 7px;
            border: 1px solid #E2E8F0;
        }
        .pipe-stage-note {
            font-size:0.82rem;
            color: #475569;
            margin-top: 0.35rem;
        }
        .compound-tok {
            background: #E8F5F2;
            color: #114F4C;
            border: 1px solid #B5DCD4;
            border-radius: 4px;
            padding: 0.05rem 0.26rem;
            font-weight: 600;
        }
        .marker-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.28rem;
            padding: 0.18rem 0.55rem;
            border-radius: 6px;
            font-size:0.82rem;
            font-weight: 600;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }

        /* Token Attention Heatmap */
        .attn-box {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.85rem;
        }
        .attn-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.65rem;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid #F1F5F9;
        }
        .attn-tokens-wrap {
            display: flex;
            flex-wrap: wrap;
            gap: 0.32rem;
            line-height: 1.9;
            padding: 0.55rem 0.65rem;
            background: #FAFBFD;
            border-radius: 9px;
            border: 1px solid #EEF2F6;
        }
        .attn-token {
            display: inline-flex;
            flex-direction: column;
            align-items: center;
            padding: 0.18rem 0.44rem;
            border-radius: 6px;
            font-size: 0.88rem;
            font-weight: 500;
            transition: transform 0.12s ease;
            cursor: default;
        }
        .attn-token:hover {
            transform: translateY(-1px);
        }
        .attn-token-w {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.8rem;

            margin-top: 0.04rem;
        }

        /* Comparison Matrix Table */
        .table-scroll {
            overflow-x: auto;
        }
        .absa-table {
            min-width: 36rem;
            overflow-wrap: normal;
            width: 100%;
            border-collapse: separate;
            border-spacing: 0;
            font-size: 0.84rem;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            overflow: hidden;
        }
        .absa-table th {
            background: #F8FAFC;
            color: #334155;
            font-weight: 700;
            text-align: left;
            padding: 0.62rem 0.78rem;
            border-bottom: 1px solid #E2E8F0;
            font-size:0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .absa-table td {
            padding: 0.58rem 0.78rem;
            border-bottom: 1px solid #F1F5F9;
            vertical-align: middle;
        }
        .absa-table tr:last-child td {
            border-bottom: none;
        }
        .row-disagree {
            background: #FFFBEB !important;
        }

        /* KPI Cards */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
            gap: 0.75rem;
            margin-bottom: 1rem;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 11px;
            padding: 0.85rem 1rem;
        }
        .kpi-label {
            font-size:0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #475569;
        }
        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.48rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0.22rem 0 0.12rem 0;
        }
        .kpi-sub {
            font-size:0.82rem;
            color: #475569;
        }

        </style>
        """
    )


# ---------------------------------------------------------------------------
# Small Reusable HTML Helpers
# ---------------------------------------------------------------------------
def sentiment_pill_html(
    label: str,
    prefix: Optional[str] = None,
    confidence: Optional[float] = None,
    show_vi: bool = False,
) -> str:
    """Return a clean color-coded HTML pill for a sentiment label."""
    style = POLARITY_STYLE.get(label, POLARITY_STYLE["None"])
    text_parts: List[str] = []
    if prefix:
        text_parts.append(f"<strong>{html.escape(prefix)}</strong>")
    lbl_text = f"{label} ({style['label_vi']})" if show_vi else label
    text_parts.append(html.escape(lbl_text))
    if confidence is not None:
        text_parts.append(f"<span style='font-family:JetBrains Mono,monospace;'>{confidence*100:.0f}%</span>")
    inner = " · ".join(text_parts)
    return (
        f"<span class='sentiment-pill' style='background:{style['bg']};"
        f"color:{style['text']};border-color:{style['border']};'>"
        f"<span class='sentiment-dot' style='background:{style['dot']};'></span>"
        f"{inner}</span>"
    )


def format_aspect_display(aspect: str) -> str:
    """Format aspect with Vietnamese display name."""
    vi = ASPECT_VI_NAMES.get(aspect, aspect)
    return f"{vi} ({aspect})"


# ---------------------------------------------------------------------------
# Header & Pipeline Inspector
# ---------------------------------------------------------------------------
def _highlight_compounds(segmented_text: str) -> str:
    """Highlight underscore Vietnamese compound tokens (`màn_hình`) inside segmented output."""
    parts: List[str] = []
    for tok in segmented_text.split():
        esc = html.escape(tok)
        if "_" in tok and not tok.startswith("emoji_"):
            parts.append(f"<span class='compound-tok'>{esc}</span>")
        else:
            parts.append(esc)
    return " ".join(parts)


def render_preprocessing_inspector(prep: Dict[str, Any]) -> None:
    """Render the live step-by-step Pure-NLP Preprocessing Pipeline Inspector."""
    badges: List[str] = []
    for item in prep.get("detected_teencode", []):
        badges.append(
            f"<span class='marker-chip' style='background:#E8F5F2;color:#114F4C;border:1px solid #B5DCD4;'>"
            f"Teencode: {html.escape(item['original'])} → {html.escape(item['normalized'])}</span>"
        )
    for item in prep.get("detected_elongations", []):
        badges.append(
            f"<span class='marker-chip' style='background:#F0FDF4;color:#166534;border:1px solid #BBF7D0;'>"
            f"Kéo dài chữ: {html.escape(item['original'])} → {html.escape(item['collapsed'])}</span>"
        )
    for item in prep.get("detected_emojis", []):
        badges.append(
            f"<span class='marker-chip' style='background:#FDF4FF;color:#86198F;border:1px solid #F0ABFC;'>"
            f"Emoji: {html.escape(item['emoji'])} → {html.escape(item['token'])}</span>"
        )
    for marker in prep.get("detected_contrast_markers", []):
        badges.append(
            f"<span class='marker-chip' style='background:#FFFBEB;color:#B45309;border:1px solid #FDE68A;'>"
            f"Tương phản: “{html.escape(marker)}”</span>"
        )
    for marker in prep.get("detected_negation_markers", []):
        badges.append(
            f"<span class='marker-chip' style='background:#FEF2F2;color:#B91C1C;border:1px solid #FECACA;'>"
            f"Phủ định: “{html.escape(marker)}”</span>"
        )

    if not badges:
        badges.append(
            "<span class='marker-chip' style='background:#F1F5F9;color:#475569;border:1px solid #CBD5E1;'>"
            "Câu chuẩn tiếng Việt · Không phát hiện teencode/từ tương phản đặc biệt</span>"
        )

    stage_cards: List[str] = []
    for step in prep.get("steps", []):
        changed_cls = "pipe-stage-changed" if step.get("changed") else ""
        if step.get("stage") == "word_segmented":
            body_html = _highlight_compounds(step.get("text", ""))
        else:
            body_html = html.escape(step.get("text", ""))
        stage_cards.append(
            f"""
            <div class="pipe-stage {changed_cls}">
                <div class="pipe-stage-title">{html.escape(step.get('title', ''))}</div>
                <div class="pipe-stage-text">{body_html or '<span style="color:#475569;">(trống)</span>'}</div>
                <div class="pipe-stage-note">{html.escape(step.get('notes', ''))}</div>
            </div>
            """
        )

    render_html(
        f"""
        <div class="absa-card">
            <div class="absa-card-header" style="margin-bottom:0.55rem;">
                <div>
                    <div class="absa-card-title">Chuẩn hóa và tách từ</div>
                    <div class="absa-card-arch">Theo dõi chính xác biến đổi từ văn bản thô → chuẩn hóa Unicode/Teencode → tách từ ghép tiếng Việt (<code>pyvi</code>)</div>
                </div>
                <span class="absa-latency-pill">{prep.get('latency_ms', 0.0):.2f} ms</span>
            </div>
            <div style="margin-bottom:0.55rem;">{''.join(badges)}</div>
            <div class="pipe-grid">{''.join(stage_cards)}</div>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Tab 1: Tier Comparison Cards & Cross-Tier Matrix
# ---------------------------------------------------------------------------
def render_tier_card(model_result: Dict[str, Any]) -> None:
    """Render one model tier card with detected aspects, polarity badges, confidence bars, and latency."""
    tier = int(model_result.get("tier", 1))
    tc = TIER_COLORS.get(tier, TIER_COLORS[1])
    status = model_result.get("status", "unavailable")
    latency = float(model_result.get("latency_ms", 0.0))

    header_html = f"""
    <div class="absa-card">
        <div class="absa-card-header">
            <div>
                <span class="absa-tier-badge" style="background:{tc['soft']};color:{tc['accent']};border:1px solid {tc['border']};">
                    {html.escape(tc['tag'])}
                </span>
                <div class="absa-card-title">{html.escape(model_result.get('display_name', model_result.get('model_key', '')))}</div>
                <div class="absa-card-arch">{html.escape(model_result.get('architecture', ''))}</div>
            </div>
            <span class="absa-latency-pill">{latency:.1f} ms</span>
        </div>
    """

    if status != "ok":
        err = html.escape(model_result.get("error") or "Checkpoint chưa sẵn sàng.")
        body_html = f"""
        <div style="background:#FFFBEB;border:1px dashed #FCD34D;border-radius:9px;padding:0.85rem;color:#92400E;font-size:0.84rem;">
            <strong>Mô hình chưa sẵn sàng</strong><br/>
            <span style="font-size:0.82rem;">{err}</span>
        </div>
        </div>
        """
        render_html(header_html + body_html)
        return

    active = model_result.get("active_aspects", [])
    if not active:
        body_html = """
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:9px;padding:0.9rem;text-align:center;color:#475569;font-size:0.84rem;">
            Không phát hiện khía cạnh nổi bật (tất cả 10 khía cạnh dự đoán <code>None</code>).
        </div>
        </div>
        """
        render_html(header_html + body_html)
    else:
        rows_html: List[str] = []
        for item in active:
            asp = item["aspect"]
            lbl = item["label"]
            conf = float(item["confidence"])
            probs = item.get("probs", [0.0, 0.0, 0.0, 0.0])
            style = POLARITY_STYLE.get(lbl, POLARITY_STYLE["None"])
            vi_name = ASPECT_VI_NAMES.get(asp, asp)
            pill = sentiment_pill_html(lbl, show_vi=True)
            rows_html.append(
                f"""
                <div class="aspect-pred-row">
                    <div class="aspect-pred-top">
                        <div>
                            <span class="aspect-name-label">{html.escape(vi_name)}</span>
                            <span class="aspect-code-sub">{html.escape(asp)}</span>
                        </div>
                        {pill}
                    </div>
                    <div class="conf-bar-track">
                        <div class="conf-bar-fill" style="width:{min(100.0, conf*100):.1f}%;background:{style['bar']};"></div>
                    </div>
                    <div class="conf-meta-row">
                        <span>Độ tin cậy: <strong>{conf*100:.1f}%</strong></span>
                        <span>Neg {probs[1]*100:.0f}% · Neu {probs[2]*100:.0f}% · Pos {probs[3]*100:.0f}%</span>
                    </div>
                </div>
                """
            )
        render_html(header_html + "".join(rows_html) + "</div>")

    # Full 10-aspect breakdown inside a compact expander
    with st.expander(f"Xem đủ 10 khía cạnh ({model_result.get('short_name', '')})", expanded=False):
        preds = model_result.get("predictions", {})
        table_rows = []
        for asp in ASPECTS:
            p = preds.get(asp, {})
            probs = p.get("probs", [1.0, 0.0, 0.0, 0.0])
            table_rows.append(
                {
                    "Khía cạnh": f"{asp}",
                    "Nhãn": p.get("label", "None"),
                    "None": f"{probs[0]*100:.1f}%",
                    "Negative": f"{probs[1]*100:.1f}%",
                    "Neutral": f"{probs[2]*100:.1f}%",
                    "Positive": f"{probs[3]*100:.1f}%",
                }
            )
        st.dataframe(table_rows, width="stretch", hide_index=True)


def render_cross_tier_matrix(
    models_out: Dict[str, Dict[str, Any]],
    model_keys: Sequence[str],
    consensus: Dict[str, Dict[str, Any]],
) -> None:
    """Render a compact cross-tier matrix highlighting consensus vs disagreement across tiers."""
    ok_keys = [k for k in model_keys if models_out.get(k, {}).get("status") == "ok"]
    if not ok_keys:
        return

    aspects = [asp for asp in ASPECTS if consensus.get(asp, {}).get("any_active")]
    if not aspects:
        st.info("Các mô hình chưa phát hiện khía cạnh nào trong đánh giá này.")
        return

    headers = "".join(
        f"<th scope='col'>{html.escape(models_out[k]['short_name'])}"
        f"<small>{models_out[k]['latency_ms']:.1f} ms</small></th>"
        for k in ok_keys
    )
    rows = []
    for asp in aspects:
        disagree = consensus[asp].get("disagreement", False)
        cells = []
        for key in ok_keys:
            pred = models_out[key]["predictions"][asp]
            style = POLARITY_STYLE[pred["label"]]
            score = f"<span>{pred['confidence']:.1%}</span>" if pred["label_id"] else ""
            cells.append(
                f"<td><div class='mobile-model'>{html.escape(models_out[key]['short_name'])}"
                f"<small>{models_out[key]['latency_ms']:.1f} ms</small></div>"
                f"<div class='score' style='background:{style['bg']};color:{style['text']}'>"
                f"{style['label_vi']}{score}</div></td>"
            )
        note = "<small>Dự đoán khác nhau</small>" if disagree else ""
        row_class = "diff" if disagree else ""
        rows.append(
            f'<tr class="{row_class}"><td><strong>{html.escape(ASPECT_VI_NAMES.get(asp, asp))}</strong>'
            f'{note}</td>{"".join(cells)}</tr>'
        )

    render_html(f"""
        <div class="result-title"><strong>So sánh dự đoán</strong>
        <span>{len(aspects)} khía cạnh &nbsp; · &nbsp; {len(ok_keys)} mô hình</span></div>
        <div class="table-scroll results">
            <table aria-label="Cảm xúc và độ tin cậy theo khía cạnh">
                <thead><tr><th scope="col">Khía cạnh<small>Điện thoại</small></th>{headers}</tr></thead>
                <tbody>{"".join(rows)}</tbody>
            </table>
        </div>
    """)


# ---------------------------------------------------------------------------
# Tab 2: Attention Heatmap & Classical TF-IDF Interpretability
# ---------------------------------------------------------------------------
def render_token_attention_heatmap(
    tokens: Sequence[str],
    weights: Sequence[float],
    aspect: str,
    label: str,
    confidence: float,
    model_display: str,
    tier: int = 3,
) -> None:
    """Render an inline HTML token-level attention heatmap for one aspect & model."""
    if not tokens or not weights:
        st.info(f"Không có trọng số attention token cho {model_display} ({aspect}).")
        return

    style = POLARITY_STYLE.get(label, POLARITY_STYLE["None"])
    rgb = style["rgb"]
    max_w = max(weights) if weights else 1.0
    max_w = max(max_w, 1e-6)

    # Top-3 attended tokens for quick academic interpretation
    indexed = sorted(enumerate(weights), key=lambda kv: kv[1], reverse=True)
    top_chips = []
    for idx, w in indexed[:4]:
        if idx < len(tokens) and w > 0:
            top_chips.append(
                f"<span class='marker-chip' style='background:rgba({rgb},0.12);color:#0F172A;"
                f"border:1px solid rgba({rgb},0.35);font-family:JetBrains Mono,monospace;'>"
                f"{html.escape(tokens[idx])} ({w*100:.1f}%)</span>"
            )

    token_spans: List[str] = []
    for tok, w in zip(tokens, weights):
        rel = min(1.0, max(0.0, float(w) / max_w))
        alpha = 0.04 + 0.50 * (rel ** 0.85)
        border_alpha = 0.12 + 0.65 * rel
        text_color = "#08151C"
        weight_pct = f"{w*100:.1f}%"
        display_tok = tok.replace("_", " ")
        title_attr = html.escape(f"Token: {tok} | Attention: {w*100:.2f}%")
        token_spans.append(
            f"<span class='attn-token' title='{title_attr}' "
            f"style='background:rgba({rgb},{alpha:.3f});color:{text_color};"
            f"border:1px solid rgba({rgb},{border_alpha:.3f});'>"
            f"<span>{html.escape(display_tok)}</span>"
            f"<span class='attn-token-w'>{weight_pct}</span>"
            f"</span>"
        )

    tc = TIER_COLORS.get(tier, TIER_COLORS[3])
    pill = sentiment_pill_html(label, confidence=confidence if label != "None" else None, show_vi=True)
    sum_w = sum(weights)

    render_html(
        f"""
        <div class="attn-box">
            <div class="attn-header">
                <div>
                    <span class="absa-tier-badge" style="background:{tc['soft']};color:{tc['accent']};border:1px solid {tc['border']};">
                        {html.escape(model_display)}
                    </span>
                    <span style="font-weight:700;font-size:0.95rem;margin-left:0.35rem;">
                        {html.escape(format_aspect_display(aspect))}
                    </span>
                </div>
                <div style="display:flex;align-items:center;gap:0.5rem;">
                    {pill}
                    <span class="absa-latency-pill">∑α = {sum_w:.2f}</span>
                </div>
            </div>
            <div class="attn-tokens-wrap">{''.join(token_spans)}</div>
            <div style="margin-top:0.55rem;font-size:0.82rem;color:#475569;">
                <strong>Từ khóa tập trung cao nhất:</strong> {''.join(top_chips)}
            </div>
        </div>
        """
    )


def build_attention_comparison_chart(
    tokens_a: Sequence[str],
    weights_a: Sequence[float],
    name_a: str,
    tokens_b: Sequence[str],
    weights_b: Sequence[float],
    name_b: str,
    aspect: str,
) -> Optional[go.Figure]:
    """Compare token attention distributions when BiLSTM & PhoBERT tokens align (or render top tokens)."""
    fig = go.Figure()
    if list(tokens_a) == list(tokens_b) and tokens_a:
        labels = [f"{t} ({i+1})" for i, t in enumerate(tokens_a)]
        fig.add_trace(
            go.Bar(
                name=name_a,
                x=labels,
                y=[w * 100 for w in weights_a],
                marker_color="#0284C7",
            )
        )
        fig.add_trace(
            go.Bar(
                name=name_b,
                x=labels,
                y=[w * 100 for w in weights_b],
                marker_color="#14746B",
            )
        )
        fig.update_layout(
            barmode="group",
            title=f"So sánh phân bố trọng số Attention (%) cho khía cạnh {aspect}",
            xaxis_title="Token trong câu đánh giá",
            yaxis_title="Trọng số Attention (%)",
            height=330,
            margin=dict(l=40, r=20, t=48, b=65),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            plot_bgcolor="#FFFFFF",
            font=dict(color="#192D35"),
            paper_bgcolor="#FFFFFF",
        )
        return fig
    return None


def build_tfidf_features_chart(
    features: Sequence[Dict[str, Any]],
    aspect: str,
    label: str,
    model_name: str,
) -> Optional[go.Figure]:
    """Build horizontal bar chart of top signed TF-IDF word/char features for Classical models."""
    if not features:
        return None
    top_items = list(features)[:12]
    top_items.reverse()
    names = [
        f"{it['feature']} [{it['stage']}]" if "stage" in it else str(it["feature"])
        for it in top_items
    ]
    vals = [float(it["weight"]) for it in top_items]
    colors = ["#10B981" if v >= 0 else "#F47B72" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"Top đặc trưng TF-IDF đóng góp — {model_name} ({aspect}: {label})",
        xaxis_title="Đóng góp đặc trưng (Feature Weight × TF-IDF)",
        yaxis_title="",
        height=max(270, 28 * len(top_items) + 90),
        margin=dict(l=160, r=55, t=46, b=40),
        plot_bgcolor="#FFFFFF",
        font=dict(color="#192D35"),
        paper_bgcolor="#FFFFFF",
        xaxis=dict(zeroline=True, zerolinecolor="#94A3B8", gridcolor="#F1F5F9"),
    )
    return fig


# ---------------------------------------------------------------------------
# Tab 3: Benchmark Dashboard & Ablation Study Charts
# ---------------------------------------------------------------------------
def build_overall_benchmark_chart(rows: List[Dict[str, Any]]) -> go.Figure:
    """Grouped bar chart comparing AD Micro-F1, AD Macro-F1, Polarity Macro-F1, Joint Micro/Macro F1."""
    models = [r["display_name"] for r in rows]
    metrics_spec = [
        ("ad_micro_f1", "AD Micro-F1", "#94A3B8"),
        ("ad_macro_f1", "AD Macro-F1", "#475569"),
        ("polarity_macro_f1", "Polarity Macro-F1", "#0EA5E9"),
        ("joint_micro_f1", "Joint Micro-F1", "#14746B"),
        ("joint_macro_f1", "Joint Macro-F1", "#10B981"),
    ]
    fig = go.Figure()
    for key, label, color in metrics_spec:
        vals = [round(float(r.get(key, 0.0)) * 100.0, 2) for r in rows]
        fig.add_trace(
            go.Bar(
                name=label,
                x=models,
                y=vals,
                marker_color=color,
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
                textfont=dict(size=12),
            )
        )
    fig.update_layout(
        barmode="group",
        title="So sánh hiệu năng tổng thể trên tập Test UIT-ViSFD (%)",
        yaxis=dict(title="Điểm số (%)", range=[0, 105], gridcolor="#F1F5F9"),
        xaxis=dict(title=""),
        height=420,
        margin=dict(l=45, r=20, t=55, b=65),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        plot_bgcolor="#FFFFFF",
        font=dict(color="#192D35"),
        paper_bgcolor="#FFFFFF",
    )
    return fig


def build_per_aspect_heatmap(rows: List[Dict[str, Any]]) -> go.Figure:
    """Interactive heatmap of Per-Aspect Joint F1 across models and 10 UIT-ViSFD aspects."""
    model_names = [r["display_name"] for r in rows]
    z_matrix: List[List[float]] = []
    text_matrix: List[List[str]] = []
    for r in rows:
        per_asp = r.get("per_aspect_joint", {})
        row_vals = []
        row_txts = []
        for asp in ASPECTS:
            val = per_asp.get(asp, 0.0)
            if isinstance(val, dict):
                val = val.get("f1", 0.0)
            pct = round(float(val) * 100.0, 1)
            row_vals.append(pct)
            row_txts.append(f"{pct:.1f}%")
        z_matrix.append(row_vals)
        text_matrix.append(row_txts)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_matrix,
            x=[f"{asp}<br>({ASPECT_VI_NAMES.get(asp, asp)})" for asp in ASPECTS],
            y=model_names,
            text=text_matrix,
            texttemplate="%{text}",
            textfont=dict(size=12, color="#10222A"),
            colorscale=["#F7FAFC", "#89CABE"],
            zmin=0,
            zmax=100,
            colorbar=dict(title="Joint F1 (%)"),
        )
    )
    fig.update_layout(
        title="Bản đồ nhiệt Joint F1 theo từng Khía cạnh (10 Aspects × Models)",
        height=max(320, 52 * len(model_names) + 140),
        margin=dict(l=170, r=30, t=52, b=70),
        plot_bgcolor="#FFFFFF",
        font=dict(color="#192D35"),
        paper_bgcolor="#FFFFFF",
    )
    return fig


def build_ablation_chart(ablation_rows: List[Dict[str, Any]], title: str) -> go.Figure:
    """Interactive chart showing ablation progression (Joint Micro-F1, Joint Macro-F1, AD Micro-F1)."""
    names = [r["name"] for r in ablation_rows]
    fig = go.Figure()
    for key, label, color in (
        ("ad_micro_f1", "AD Micro-F1", "#0EA5E9"),
        ("polarity_macro_f1", "Polarity Macro-F1", "#F59E0B"),
        ("joint_micro_f1", "Joint Micro-F1", "#14746B"),
        ("joint_macro_f1", "Joint Macro-F1", "#10B981"),
    ):
        vals = [round(float(r.get(key, 0.0)) * 100.0, 2) for r in ablation_rows]
        if any(v > 0 for v in vals):
            fig.add_trace(
                go.Bar(
                    name=label,
                    x=names,
                    y=vals,
                    marker_color=color,
                    text=[f"{v:.2f}%" for v in vals],
                    textposition="outside",
                    textfont=dict(size=12),
                )
            )
    fig.update_layout(
        barmode="group",
        title=title,
        yaxis=dict(title="Điểm số (%)", range=[0, 105], gridcolor="#F1F5F9"),
        xaxis=dict(title="", tickangle=-15),
        height=400,
        margin=dict(l=45, r=20, t=52, b=95),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        plot_bgcolor="#FFFFFF",
        font=dict(color="#192D35"),
        paper_bgcolor="#FFFFFF",
    )
    return fig


def build_confusion_matrix_chart(cm: Sequence[Sequence[int]], title: str) -> go.Figure:
    """Interactive 4x4 Confusion Matrix (None / Negative / Neutral / Positive)."""
    labels = ["None", "Negative", "Neutral", "Positive"]
    z = [[int(v) for v in row] for row in cm]
    row_totals = [max(1, sum(row)) for row in z]
    z_norm = [[round(val / tot * 100.0, 1) for val in row] for row, tot in zip(z, row_totals)]
    text = [
        [f"{val:,}<br>({pct:.1f}%)" for val, pct in zip(row, pct_row)]
        for row, pct_row in zip(z, z_norm)
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_norm,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=12, color="#10222A"),
            colorscale=["#F7FAFC", "#89CABE"],
            zmin=0,
            zmax=100,
            colorbar=dict(title="Tỷ lệ hàng (%)"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Nhãn dự đoán (Predicted)",
        yaxis_title="Nhãn thực tế (Gold)",
        yaxis=dict(autorange="reversed"),
        height=390,
        margin=dict(l=80, r=30, t=50, b=55),
        plot_bgcolor="#FFFFFF",
        font=dict(color="#192D35"),
        paper_bgcolor="#FFFFFF",
    )
    return fig


# ---------------------------------------------------------------------------
# Tab 4: Linguistic Error Analysis Explorer Helpers
# ---------------------------------------------------------------------------
def build_linguistic_slices_chart(
    slice_names: List[str],
    model_scores: Dict[str, List[float]],
) -> go.Figure:
    """Grouped bar chart of Joint Micro-F1 across linguistic slices for all tiers."""
    palette = ["#475569", "#0EA5E9", "#14746B", "#10B981", "#F59E0B", "#EC4899"]
    fig = go.Figure()
    for idx, (model_label, scores) in enumerate(model_scores.items()):
        fig.add_trace(
            go.Bar(
                name=model_label,
                x=slice_names,
                y=[round(s * 100.0, 2) for s in scores],
                marker_color=palette[idx % len(palette)],
                text=[f"{s*100:.1f}%" for s in scores],
                textposition="outside",
                textfont=dict(size=12),
            )
        )
    fig.update_layout(
        barmode="group",
        title="Hiệu năng Joint F1 theo từng hiện tượng ngôn ngữ học tiếng Việt (%)",
        yaxis=dict(title="Joint Micro-F1 (%)", range=[0, 105], gridcolor="#F1F5F9"),
        xaxis=dict(title="", tickangle=-12),
        height=400,
        margin=dict(l=45, r=20, t=52, b=80),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        plot_bgcolor="#FFFFFF",
        font=dict(color="#192D35"),
        paper_bgcolor="#FFFFFF",
    )
    return fig


def _format_pairs_pills(
    pairs: Dict[str, str],
    gold_pairs: Optional[Dict[str, str]] = None,
) -> str:
    """Render aspect#polarity pairs as semantic pills, optionally marking hits/misses vs gold."""
    if not pairs:
        return "<span style='color:#475569;font-size:0.8rem;'>(None — không phát hiện khía cạnh)</span>"
    pills = []
    for asp, pol in pairs.items():
        if pol == "None":
            continue
        mark = ""
        if gold_pairs is not None:
            mark = "✓ " if gold_pairs.get(asp) == pol else "✗ "
        pills.append(sentiment_pill_html(pol, prefix=f"{mark}{asp}"))
    if not pills:
        return "<span style='color:#475569;font-size:0.8rem;'>(None)</span>"
    return "<div style='display:flex;flex-wrap:wrap;gap:0.35rem;'>" + "".join(pills) + "</div>"


def render_error_example_card(example: Dict[str, Any], index_num: int) -> None:
    """Render a concrete UIT-ViSFD test review comparing Gold vs Tier 1/2/3 predictions."""
    text = str(example.get("text") or example.get("review") or "")
    sample_id = example.get("id", index_num)
    tags = example.get("phenomena") or example.get("slices") or example.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    gold = example.get("gold") or example.get("gold_pairs") or {}
    preds_by_model = example.get("predictions") or example.get("model_predictions") or {}

    # Highlight contrast/negation keywords subtly in text
    escaped_text = html.escape(text)
    for kw in ("nhưng mà", "tuy nhiên", "nhưng", "không hề", "không", "chưa", "chẳng", "tuy", "cơ mà"):
        escaped_text = re.sub(
            rf"(?i)(?<!\w)({re.escape(kw)})(?!\w)",
            r"<mark style='background:#FEF3C7;color:#92400E;padding:0 3px;border-radius:3px;'>\1</mark>",
            escaped_text,
        )

    tag_chips = "".join(
        f"<span class='marker-chip' style='background:#E8F5F2;color:#114F4C;border:1px solid #B5DCD4;'>"
        f"{html.escape(str(t))}</span>"
        for t in tags
    )

    model_rows = []
    for m_name, m_pairs in preds_by_model.items():
        if isinstance(m_pairs, list):
            # Support list of [aspect, polarity] or "ASPECT#Pol"
            parsed_dict = {}
            for item in m_pairs:
                if isinstance(item, str) and "#" in item:
                    a, p = item.split("#", 1)
                    parsed_dict[a.strip()] = p.strip()
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    parsed_dict[str(item[0])] = str(item[1])
            m_pairs = parsed_dict
        exact = (m_pairs == gold)
        badge = (
            "<span style='color:#047857;font-weight:700;font-size:0.82rem;'>✓ Khớp 100%</span>"
            if exact
            else "<span style='color:#DC2626;font-weight:700;font-size:0.82rem;'>✗ Có sai lệch</span>"
        )
        model_rows.append(
            f"""
            <tr>
                <td style="width:210px;font-weight:600;color:#1E293B;">{html.escape(str(m_name))}</td>
                <td>{_format_pairs_pills(m_pairs, gold_pairs=gold)}</td>
                <td style="width:110px;text-align:right;">{badge}</td>
            </tr>
            """
        )

    render_html(
        f"""
        <div class="absa-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.5rem;">
                <span class="absa-latency-pill">Test Sample #{html.escape(str(sample_id))}</span>
                <div>{tag_chips}</div>
            </div>
            <div style="font-size:0.95rem;line-height:1.6;color:#0F172A;background:#F8FAFC;
                        padding:0.7rem 0.9rem;border-radius:9px;border-left:3px solid #125B57;margin-bottom:0.75rem;">
                “{escaped_text}”
            </div>
            <div class="table-scroll"><table class="absa-table">
                <tbody>
                    <tr style="background:#F8FAFC;">
                        <td style="width:210px;font-weight:700;color:#0F172A;">Nhãn chuẩn (Gold)</td>
                        <td colspan="2">{_format_pairs_pills(gold)}</td>
                    </tr>
                    {''.join(model_rows)}
                </tbody>
            </table></div>
        </div>
        """
    )
