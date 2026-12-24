# -*- coding: utf-8 -*-
"""
Print-First Black & White 300 DPI Asset Generator for the NLP Report (VKU Format)
Generates 20 crisp grayscale/hatched figures in `e:/Agent_Staff/vietnamese-absa/reports/figures_bw/`
reading 100% real data from UIT-ViSFD, training metrics JSONs, and real Demo UI screenshots.
"""
from __future__ import annotations

import csv
import json
import os
import textwrap
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

ABSA_ROOT = Path(r"e:\Agent_Staff\vietnamese-absa")
VIPULSE_ROOT = Path(r"e:\Agent_Staff\vipulse")
OUT_DIR = ABSA_ROOT / "reports" / "figures_bw"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300
ASPECTS = [
    "BATTERY", "CAMERA", "DESIGN", "FEATURES", "GENERAL",
    "PERFORMANCE", "PRICE", "SCREEN", "SER&ACC", "STORAGE",
]
ASPECT_VI = {
    "BATTERY": "Pin & Sạc",
    "CAMERA": "Camera",
    "DESIGN": "Thiết kế",
    "FEATURES": "Tính năng",
    "GENERAL": "Tổng thể",
    "PERFORMANCE": "Hiệu năng",
    "PRICE": "Giá cả",
    "SCREEN": "Màn hình",
    "SER&ACC": "Dịch vụ & PK",
    "STORAGE": "Bộ nhớ",
}
MODEL_SHORT = {
    "phobert_multitask": "PhoBERT-MT (T3)",
    "phobert_vanilla": "PhoBERT-CLS (T3)",
    "bilstm_attention": "BiLSTM+Attn (T2)",
    "bilstm_maxpool": "BiLSTM-MaxPool (T2)",
    "classical_svm": "SVM 2-Stage (T1)",
    "classical_svm_direct4": "SVM Direct4 (T1)",
    "classical_logreg": "LogReg 2-Stage (T1)",
}

# Print-First B&W Global Matplotlib Style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.9,
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "text.color": "#000000",
    "font.size": 9.5,
})


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig, name: str):
    out_path = OUT_DIR / name
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.14, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"  [OK] {name} ({out_path.stat().st_size // 1024} KB)")


def _draw_box(ax, x, y, w, h, title, body="", fc="#FFFFFF", lw=1.2, ls="-", title_fs=9.0, body_fs=7.6):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=fc, edgecolor="#000000", linewidth=lw, linestyle=ls,
    )
    ax.add_patch(rect)
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=title_fs, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=body_fs, linespacing=1.28)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", linespacing=1.25)


def _arrow(ax, x1, y1, x2, y2, ls="-", lw=1.1, label="", lx=0, ly=0, fs=7.5):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color="#000000", lw=lw, linestyle=ls),
    )
    if label:
        ax.text(lx or (x1 + x2) / 2, ly or (y1 + y2) / 2, label, ha="center", va="center", fontsize=fs,
                bbox=dict(boxstyle="square,pad=0.12", facecolor="#FFFFFF", edgecolor="none"))


# ---------------------------------------------------------------------------
# 1. F1_01: System Overview 3-Tier B&W Block Diagram
# ---------------------------------------------------------------------------
def make_f1_01():
    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.5, 0.94, "KIẾN TRÚC TỔNG THỂ HỆ THỐNG PHÂN TÍCH CẢM XÚC THEO KHÍA CẠNH THUẦN NLP", ha="center", va="center", fontsize=10.8, fontweight="bold")

    _draw_box(ax, 0.02, 0.34, 0.17, 0.36, "DỮ LIỆU ĐẦU VÀO", "UIT-ViSFD\n(11.122 đánh giá)\n10 khía cạnh × 4 nhãn\n+ Adapter VLSP-2018", fc="#EFEFEF")
    _draw_box(ax, 0.23, 0.34, 0.18, 0.36, "TIỀN XỬ LÝ 7 BƯỚC", "NFC · Dấu thanh\nEmoji · Kéo dài ký tự\n340 mục Teencode\nTách từ pyvi", fc="#FFFFFF")

    _draw_box(ax, 0.46, 0.65, 0.22, 0.19, "Tầng 1: Classical ML", "Word(1,2) + Char(3,5)\n+ 36 đặc trưng NN · SVM", fc="#F5F5F5")
    _draw_box(ax, 0.46, 0.42, 0.22, 0.19, "Tầng 2: BiLSTM + Attn", "FastText 200d + Char-CNN\n2L BiLSTM + 10-Q Attn", fc="#E2E2E2")
    _draw_box(ax, 0.46, 0.19, 0.22, 0.19, "Tầng 3: PhoBERT-v2 MT", "Last-4 Pool + 10-Q Attn\n3 Head Đa nhiệm + MSD", fc="#CECECE", lw=1.6)

    _draw_box(ax, 0.74, 0.56, 0.24, 0.26, "ĐÁNH GIÁ & XAI", "AD / Pol / Joint F1\nMcNemar · 12 lát cắt lỗi\nTrọng số Attention (∑α=1)", fc="#FFFFFF")
    _draw_box(ax, 0.74, 0.22, 0.24, 0.27, "ỨNG DỤNG THỰC TẾ", "1. Streamlit Demo (4 Tab)\n2. ViPulse On-Premise:\n   Cascade · Bẫy 4-5 sao\n   Ticket · Cảnh báo 24h", fc="#EFEFEF")

    _arrow(ax, 0.19, 0.52, 0.23, 0.52)
    _arrow(ax, 0.41, 0.56, 0.46, 0.74)
    _arrow(ax, 0.41, 0.52, 0.46, 0.52)
    _arrow(ax, 0.41, 0.48, 0.46, 0.29)
    _arrow(ax, 0.68, 0.74, 0.74, 0.69)
    _arrow(ax, 0.68, 0.52, 0.74, 0.66)
    _arrow(ax, 0.68, 0.29, 0.74, 0.62)
    _arrow(ax, 0.68, 0.50, 0.74, 0.37)
    _arrow(ax, 0.68, 0.28, 0.74, 0.33)
    ax.text(0.5, 0.06, "100% Thuần NLP nội bộ (On-Premise) — Không phụ thuộc API mô hình ngôn ngữ lớn thương mại", ha="center", va="center", fontsize=8.4, style="italic")
    _save(fig, "F1_01_System_Overview_3Tier_BW.png")


# ---------------------------------------------------------------------------
# 2. F2_01: Real Raw Train.csv Snapshot (Print-Ready File Inspection)
# ---------------------------------------------------------------------------
def make_f2_01():
    raw_csv = ABSA_ROOT / "data" / "raw" / "Train.csv"
    rows = []
    with raw_csv.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            rows.append(row)
            if idx >= 4:
                break

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # File banner header
    hdr = mpatches.Rectangle((0.01, 0.88), 0.98, 0.10, facecolor="#E6E6E6", edgecolor="#000000", linewidth=1.2)
    ax.add_patch(hdr)
    ax.text(0.03, 0.942, "TỆP DỮ LIỆU HUẤN LUYỆN GỐC:  data/raw/Train.csv  (UTF-8 · 2,24 MB · 7.786 mẫu Train)", ha="left", va="center", fontsize=9.2, fontweight="bold")
    ax.text(0.03, 0.901, "Cấu trúc tổng thể UIT-ViSFD: Train.csv (7.786)  |  Dev.csv (1.112)  |  Test.csv (2.224)  →  Tổng: 11.122 đánh giá thực (0 trùng lặp chuỗi gốc)", ha="left", va="center", fontsize=7.6)

    table_data = []
    for r in rows:
        comment = textwrap.fill(str(r.get("comment", "")).strip()[:135] + ("..." if len(str(r.get("comment", ""))) > 135 else ""), width=44)
        raw_lbl = str(r.get("label", "")).strip().replace(";", "; ")
        label = textwrap.fill(raw_lbl, width=36, break_long_words=False)
        table_data.append([
            str(r.get("index", "")),
            comment,
            f"{r.get('n_star', '')} sao",
            str(r.get("date_time", "")),
            label,
        ])

    tbl = ax.table(
        cellText=table_data,
        colLabels=["index", "comment (Nội dung đánh giá gốc tiếng Việt)", "n_star", "date_time", "label ({ASPECT#Polarity})"],
        colWidths=[0.055, 0.415, 0.065, 0.115, 0.33],
        loc="center",
        bbox=[0.01, 0.04, 0.98, 0.81],
    )
    tbl.auto_set_font_size(False)
    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_edgecolor("#000000")
        cell.set_linewidth(0.75)
        if ri == 0:
            cell.set_facecolor("#D9D9D9")
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_fontsize(8.0)
            cell.get_text().set_ha("center")
        else:
            cell.set_facecolor("#FFFFFF" if ri % 2 == 1 else "#F7F7F7")
            cell.get_text().set_fontsize(6.6 if ci == 4 else 7.3)
            cell.get_text().set_ha("center" if ci in (0, 2, 3) else "left")
            cell.get_text().set_va("center")
    _save(fig, "F2_01_Raw_Train_CSV_Snapshot_BW.png")


# ---------------------------------------------------------------------------
# 3. F2_02: Processed train.jsonl Structure Snapshot
# ---------------------------------------------------------------------------
def make_f2_02():
    jsonl_path = ABSA_ROOT / "data" / "processed" / "train.jsonl"
    samples = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in (0, 1, 3):
                samples.append(json.loads(line))
            if i > 4:
                break

    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    hdr = mpatches.Rectangle((0.01, 0.87), 0.98, 0.11, facecolor="#E6E6E6", edgecolor="#000000", linewidth=1.2)
    ax.add_patch(hdr)
    ax.text(0.03, 0.935, "TỆP DỮ LIỆU ĐÃ TIỀN XỬ LÝ:  data/processed/train.jsonl  (UTF-8 JSONL · 7,09 MB · 7.786 bản ghi)", ha="left", va="center", fontsize=9.2, fontweight="bold")
    ax.text(0.03, 0.892, "Mã hóa vector 10 khía cạnh theo thứ tự cố định: [BAT, CAM, DES, FEA, GEN, PER, PRI, SCR, SER, STO]  |  0=None, 1=Negative, 2=Neutral, 3=Positive", ha="left", va="center", fontsize=7.4)

    table_data = []
    for s in samples:
        t_raw = textwrap.fill(s["text"][:105] + ("..." if len(s["text"]) > 105 else ""), width=30)
        t_seg = textwrap.fill(s["text_segmented"][:105] + ("..." if len(s["text_segmented"]) > 105 else ""), width=30)
        vec_str = str(s["label_vector"])
        active = ", ".join(f"{k}:{v}" for k, v in s["labels"].items() if v > 0)
        active_w = textwrap.fill(active or "(All None)", width=24)
        table_data.append([str(s["id"]), t_raw, t_seg, f"{s['n_stars']} sao", f"{vec_str}\n({active_w})"])

    tbl = ax.table(
        cellText=table_data,
        colLabels=["id", "text (Văn bản gốc)", "text_segmented (Sau pyvi)", "Sao", "label_vector (10 chiều × 4 lớp)"],
        colWidths=[0.05, 0.28, 0.29, 0.06, 0.30],
        loc="center",
        bbox=[0.01, 0.05, 0.98, 0.79],
    )
    tbl.auto_set_font_size(False)
    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_edgecolor("#000000")
        cell.set_linewidth(0.75)
        if ri == 0:
            cell.set_facecolor("#D9D9D9")
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_fontsize(8.0)
            cell.get_text().set_ha("center")
        else:
            cell.set_facecolor("#FFFFFF" if ri % 2 == 1 else "#F7F7F7")
            cell.get_text().set_fontsize(7.2)
            cell.get_text().set_ha("center" if ci in (0, 3) else "left")
            cell.get_text().set_va("center")
    _save(fig, "F2_02_Processed_JSONL_Structure_BW.png")


# ---------------------------------------------------------------------------
# 4. F2_03: EDA Aspect x Polarity Distribution (Hatched B&W Stacked Bar)
# ---------------------------------------------------------------------------
def make_f2_03():
    eda = _load_json(ABSA_ROOT / "data" / "processed" / "eda_stats.json")
    ad = eda["aspect_distribution"]
    # Sort ascending so largest appears at top in barh
    items = sorted(ad.items(), key=lambda kv: kv[1].get("active_count", 0))
    labels = [f"{ASPECT_VI[k]} ({k})" for k, _ in items]
    pos = np.array([v["total"]["Positive"] for _, v in items])
    neu = np.array([v["total"]["Neutral"] for _, v in items])
    neg = np.array([v["total"]["Negative"] for _, v in items])
    totals = pos + neu + neg

    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    y = np.arange(len(labels))
    h = 0.62
    ax.barh(y, pos, height=h, color="#E8E8E8", edgecolor="#000000", linewidth=0.8, hatch="", label="Tích cực (Positive: 19.124 | 56,4%)")
    ax.barh(y, neu, left=pos, height=h, color="#B0B0B0", edgecolor="#000000", linewidth=0.8, hatch="///", label="Trung lập (Neutral: 4.101 | 12,1%)")
    ax.barh(y, neg, left=pos + neu, height=h, color="#4A4A4A", edgecolor="#000000", linewidth=0.8, hatch="xxx", label="Tiêu cực (Negative: 10.685 | 31,5%)")

    for i, tot in enumerate(totals):
        ax.text(tot + 90, i, f"{tot:,}".replace(",", "."), va="center", ha="left", fontsize=8.3, fontweight="bold")

    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlabel("Số lượt đề cập khía cạnh (trên 11.122 đánh giá UIT-ViSFD)", fontsize=9.5, fontweight="bold")
    ax.set_title("Phân bố 10 khía cạnh theo 3 lớp cực tính trên bộ dữ liệu UIT-ViSFD", fontsize=10.8, fontweight="bold", pad=12)
    ax.set_xlim(0, max(totals) * 1.15)
    ax.grid(axis="x", linestyle=":", color="#888888", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#000000", fontsize=8.2)
    _save(fig, "F2_03_EDA_Aspect_Polarity_BW.png")


# ---------------------------------------------------------------------------
# 5. F2_04: 7-Step Pure-NLP Preprocessing Pipeline B&W
# ---------------------------------------------------------------------------
def make_f2_04():
    steps = [
        ("1. Unicode NFC", "Chuẩn hóa mã hóa\n& khoảng trắng thừa"),
        ("2. Dấu thanh", "hoà → hòa, thuỷ → thủy\n(Bảo vệ qu-/gi-)"),
        ("3. Emoji/Icon", "Biểu cảm buồn -> emoji_neg\nBiểu cảm thích -> emoji_pos"),
        ("4. Kéo dài ký tự", "đẹpppp quáaaaa\n→ đẹp quá (giữ cứu/lưu)"),
        ("5. Từ điển Teencode", "247 từ đơn + 93 cụm\n(Bảo vệ 500k/4k/mAh)"),
        ("6. Giữ chữ hoa", "Bảo toàn tên hãng\ncho fastBPE PhoBERT"),
        ("7. Tách từ pyvi", "màn hình → màn_hình\nđiện thoại → điện_thoại"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.92, "ĐƯỜNG ỐNG TIỀN XỬ LÝ THUẦN NLP TIẾNG VIỆT 7 BƯỚC ĐỘC LẬP", ha="center", va="center", fontsize=10.8, fontweight="bold")

    w, h, gap = 0.123, 0.34, 0.015
    x0 = 0.025
    y0 = 0.48
    for i, (t, b) in enumerate(steps):
        xi = x0 + i * (w + gap)
        fc = "#FFFFFF" if i % 2 == 0 else "#E8E8E8"
        _draw_box(ax, xi, y0, w, h, t, b, fc=fc, title_fs=7.6, body_fs=6.5)
        if i < len(steps) - 1:
            _arrow(ax, xi + w, y0 + h / 2, xi + w + gap, y0 + h / 2, lw=1.0)

    # Trace box below (plain thin black frame)
    tr = mpatches.Rectangle((0.025, 0.08), 0.95, 0.30, facecolor="#F8F8F8", edgecolor="#000000", linewidth=1.0, linestyle="--")
    ax.add_patch(tr)
    ax.text(0.045, 0.32, "VÍ DỤ VẾT BIẾN ĐỔI THỰC TẾ:", ha="left", va="center", fontsize=8.3, fontweight="bold")
    ax.text(0.045, 0.245, "Gốc:           \"Đt xài cx đc, pin okela lắm nhg cam chụp hơi mờ vs nv tgdd tư vấn ko nhiệt tình lắm [emoji]\"", ha="left", va="center", fontsize=7.9)
    ax.text(0.045, 0.180, "text_norm:     \"Điện thoại xài cũng được, pin tốt lắm nhưng camera chụp hơi mờ với nhân viên thế giới di động tư vấn không nhiệt tình lắm emoji_neg\"", ha="left", va="center", fontsize=7.4)
    ax.text(0.045, 0.118, "text_segmented: \"Điện_thoại xài cũng được , pin tốt lắm nhưng camera chụp hơi mờ với nhân_viên thế_giới di_động tư_vấn không nhiệt_tình lắm emoji_neg\"", ha="left", va="center", fontsize=7.4)
    _save(fig, "F2_04_Preprocessing_7Step_Pipeline_BW.png")


# ---------------------------------------------------------------------------
# 6. F2_05: Tier 2 BiLSTM + Aspect-Specific Attention Architecture B&W
# ---------------------------------------------------------------------------
def make_f2_05():
    fig, ax = plt.subplots(figsize=(9.8, 4.1))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.93, "KIẾN TRÚC TẦNG 2 — BiLSTM + SELF-ATTENTION + 10-QUERY ASPECT ATTENTION (3,99M PARAMS)", ha="center", va="center", fontsize=10.2, fontweight="bold")

    _draw_box(ax, 0.02, 0.35, 0.13, 0.30, "text_segmented\nT ≤ 128 token", "", fc="#FFFFFF", title_fs=7.8)
    _draw_box(ax, 0.19, 0.56, 0.16, 0.23, "FastText 200d", "Khởi tạo nội miền\nvocab = 4.353 từ", fc="#EFEFEF", title_fs=8.0, body_fs=6.8)
    _draw_box(ax, 0.19, 0.22, 0.16, 0.23, "Char-CNN 96d", "kernels=(2, 3, 4)\n32 filters / kernel", fc="#EFEFEF", title_fs=8.0, body_fs=6.8)
    _draw_box(ax, 0.39, 0.34, 0.14, 0.32, "2L BiLSTM", "Concat 296d\nSpatialDropout\nhidden=192→384", fc="#DCDCDC", title_fs=8.2, body_fs=6.8)
    _draw_box(ax, 0.57, 0.34, 0.12, 0.32, "MHSA", "4 heads\nResidual +\nLayerNorm", fc="#FFFFFF", title_fs=8.2, body_fs=6.8)
    _draw_box(ax, 0.73, 0.30, 0.12, 0.40, "10-Query\nBahdanau\nAttention", "q_1..q_10 học được\nTổng α = 1,0\nc_a in R^384", fc="#C9C9C9", lw=1.5, title_fs=7.8, body_fs=6.6)
    _draw_box(ax, 0.88, 0.30, 0.10, 0.40, "Multi-Task\nHeads\n(10 × 4)", "AD + Pol\n+ Joint\nDev Tune", fc="#EFEFEF", title_fs=7.6, body_fs=6.6)

    _arrow(ax, 0.15, 0.55, 0.19, 0.67)
    _arrow(ax, 0.15, 0.45, 0.19, 0.34)
    _arrow(ax, 0.35, 0.67, 0.39, 0.56)
    _arrow(ax, 0.35, 0.34, 0.39, 0.44)
    _arrow(ax, 0.53, 0.50, 0.57, 0.50)
    _arrow(ax, 0.69, 0.50, 0.73, 0.50)
    _arrow(ax, 0.85, 0.50, 0.88, 0.50)
    ax.text(0.5, 0.08, "Độ trễ thực đo: 9,37 ms/mẫu (GPU) · Checkpoint 15,36 MB · Joint Micro-F1: 81,91% · Đối chứng Ablation: BiLSTM-MaxPool (3,52M params)", ha="center", va="center", fontsize=7.9, style="italic")
    _save(fig, "F2_05_Tier2_BiLSTM_Attention_Arch_BW.png")


# ---------------------------------------------------------------------------
# 7. F2_06: Tier 3 PhoBERT Multi-Task Architecture B&W
# ---------------------------------------------------------------------------
def make_f2_06():
    fig, ax = plt.subplots(figsize=(10.0, 4.3))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.93, "KIẾN TRÚC TẦNG 3 — PhoBERT-base-v2 ĐA NHIỆM + 10-QUERY ASPECT ATTENTION (137,4M PARAMS)", ha="center", va="center", fontsize=10.0, fontweight="bold")

    _draw_box(ax, 0.02, 0.36, 0.14, 0.28, "text_segmented\nfastBPE\nmax_len = 128", "", fc="#FFFFFF", title_fs=7.6)
    _draw_box(ax, 0.19, 0.26, 0.18, 0.48, "PhoBERT-base-v2", "12 Transformer Layers\n\nBottom-6 + Emb:\nĐóng băng (FP16)\n\nTop-6 Layers:\nHuấn luyện (BF16)", fc="#E8E8E8", title_fs=8.0, body_fs=6.7)
    _draw_box(ax, 0.40, 0.32, 0.13, 0.36, "Last-4-Layer\nWeighted Pool", "H = sum(w_l * H^(l))\nl = 9..12\n(w_l học được)", fc="#FFFFFF", title_fs=7.7, body_fs=6.7)
    _draw_box(ax, 0.56, 0.30, 0.13, 0.40, "10-Query\nAspect Attn", "α: [B, 10, T]\nTổng α = 1,0\nConcat\n[c_a ; h_CLS ; h_mean]", fc="#C9C9C9", lw=1.5, title_fs=7.8, body_fs=6.5)

    _draw_box(ax, 0.72, 0.65, 0.14, 0.18, "Head 1: AD", "10 Binary Logits\nBCE Loss (×0,5)", fc="#F5F5F5", title_fs=7.6, body_fs=6.5)
    _draw_box(ax, 0.72, 0.41, 0.14, 0.18, "Head 2: Polarity", "10 × 3 Masked\nFocal Loss (×0,5)", fc="#F5F5F5", title_fs=7.6, body_fs=6.5)
    _draw_box(ax, 0.72, 0.17, 0.14, 0.18, "Head 3: Joint 4c", "10 × 4 · 5× MSD\nFocal Loss (×1,0)", fc="#DCDCDC", lw=1.4, title_fs=7.6, body_fs=6.5)

    _draw_box(ax, 0.89, 0.32, 0.095, 0.36, "Fusion &\nNgưỡng\nDev", "α_fuse=0,70\nτₐ tối ưu\ntrên Dev", fc="#FFFFFF", title_fs=7.6, body_fs=6.5)

    _arrow(ax, 0.16, 0.50, 0.19, 0.50)
    _arrow(ax, 0.37, 0.50, 0.40, 0.50)
    _arrow(ax, 0.53, 0.50, 0.56, 0.50)
    _arrow(ax, 0.69, 0.55, 0.72, 0.74)
    _arrow(ax, 0.69, 0.50, 0.72, 0.50)
    _arrow(ax, 0.69, 0.45, 0.72, 0.26)
    _arrow(ax, 0.86, 0.74, 0.89, 0.56)
    _arrow(ax, 0.86, 0.50, 0.89, 0.50)
    _arrow(ax, 0.86, 0.26, 0.89, 0.44)
    ax.text(0.5, 0.07, "Tối ưu MX570 2 GB VRAM: Dynamic Length Bucketing + BF16 AMP + Fused AdamW → tăng tốc 4,04× (11,4 phút/epoch, đỉnh VRAM 1.327,5 MB)", ha="center", va="center", fontsize=7.8, style="italic")
    _save(fig, "F2_06_Tier3_PhoBERT_MultiTask_Arch_BW.png")


# ---------------------------------------------------------------------------
# 8. F3_01: Real Training Curves (Train Loss & Dev Joint Micro-F1)
# ---------------------------------------------------------------------------
def make_f3_01():
    ph = _load_json(ABSA_ROOT / "outputs" / "metrics" / "phobert_multitask_history.json")["history"]
    bi = _load_json(ABSA_ROOT / "outputs" / "metrics" / "bilstm_attention_history.json")["history"]
    pv = _load_json(ABSA_ROOT / "outputs" / "metrics" / "phobert_vanilla_history.json")["history"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))

    ax1.plot([x["epoch"] for x in ph], [x["train_loss"] for x in ph], "-o", color="#000000", lw=1.8, ms=5.5, label="PhoBERT-MT (T3, 6 epoch)")
    ax1.plot([x["epoch"] for x in pv], [x["train_loss"] for x in pv], "--s", color="#555555", lw=1.5, ms=5.0, label="PhoBERT-CLS Vanilla (T3, 4 epoch)")
    ax1.plot([x["epoch"] for x in bi], [x["train_loss"] for x in bi], ":^", color="#222222", lw=1.3, ms=3.8, label="BiLSTM+Attn (T2, 20 epoch)")
    ax1.set_title("(a) Hàm mất mát huấn luyện (Train Loss)", fontsize=9.8, fontweight="bold")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Training Loss")
    ax1.grid(True, linestyle=":", color="#999999", linewidth=0.6)
    ax1.legend(fontsize=7.6, frameon=True, edgecolor="#000000")

    ax2.plot([x["epoch"] for x in ph], [x["dev_joint_micro_f1"] * 100 for x in ph], "-o", color="#000000", lw=1.8, ms=5.5, label="PhoBERT-MT (Best Ep.6: 83,04%*)")
    ax2.plot([x["epoch"] for x in pv], [x["dev_joint_micro_f1"] * 100 for x in pv], "--s", color="#555555", lw=1.5, ms=5.0, label="PhoBERT-CLS Vanilla (4 epoch)")
    ax2.plot([x["epoch"] for x in bi], [x["dev_joint_micro_f1"] * 100 for x in bi], ":^", color="#222222", lw=1.3, ms=3.8, label="BiLSTM+Attn (20 epoch)")
    ax2.set_title("(b) Joint Micro-F1 trên tập Dev (%)", fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Dev Joint Micro-F1 (%)")
    ax2.set_ylim(66, 86)
    ax2.grid(True, linestyle=":", color="#999999", linewidth=0.6)
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True, edgecolor="#000000")
    fig.suptitle("Quá trình hội tụ thực tế của các mô hình Tầng 2 và Tầng 3", fontsize=10.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "F3_01_Training_Curves_BW.png")


# ---------------------------------------------------------------------------
# 9. F3_02: 7-Model Comparison Grouped Bar Chart (B&W Hatched)
# ---------------------------------------------------------------------------
def make_f3_02():
    cs = _load_json(ABSA_ROOT / "outputs" / "metrics" / "comparison_summary.json")
    lb = list(reversed(cs["leaderboard"]))  # worst -> best left to right
    names = [MODEL_SHORT.get(x["model_name"], x["model_name"]) for x in lb]
    ad = [x["ad_micro_f1"] * 100 for x in lb]
    pol = [x["polarity_macro_f1"] * 100 for x in lb]
    jmic = [x["joint_micro_f1"] * 100 for x in lb]
    jmac = [x["joint_macro_f1"] * 100 for x in lb]

    x = np.arange(len(names))
    w = 0.20
    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    b1 = ax.bar(x - 1.5 * w, ad, width=w, color="#FFFFFF", edgecolor="#000000", lw=0.8, hatch="", label="AD Micro-F1")
    b2 = ax.bar(x - 0.5 * w, pol, width=w, color="#D4D4D4", edgecolor="#000000", lw=0.8, hatch="///", label="Polarity Macro-F1 (Gold)")
    b3 = ax.bar(x + 0.5 * w, jmic, width=w, color="#808080", edgecolor="#000000", lw=0.8, hatch="", label="Joint Micro-F1")
    b4 = ax.bar(x + 1.5 * w, jmac, width=w, color="#303030", edgecolor="#000000", lw=0.8, hatch="...", label="Joint Macro-F1")

    for bars in (b3,):
        for rect in bars:
            val = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, val + 0.6, f"{val:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax.set_xticks(x); ax.set_xticklabels(names, rotation=16, ha="right", fontsize=8.3)
    ax.set_ylabel("F1-Score (%)", fontweight="bold")
    ax.set_ylim(60, 99)
    ax.set_title("So sánh hiệu năng 07 mô hình qua 3 tầng kiến trúc (Tập Test UIT-ViSFD, N = 2.224)", fontsize=10.6, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle=":", color="#888888", linewidth=0.6); ax.set_axisbelow(True)
    ax.legend(loc="upper left", ncol=4, fontsize=8.0, frameon=True, edgecolor="#000000")
    _save(fig, "F3_02_Model_Comparison_Bar_BW.png")


# ---------------------------------------------------------------------------
# 10. F3_03: Per-Aspect Joint F1 Heatmap (Greys Colormap)
# ---------------------------------------------------------------------------
def make_f3_03():
    cs = _load_json(ABSA_ROOT / "outputs" / "metrics" / "comparison_summary.json")
    models_order = [
        "classical_logreg", "classical_svm_direct4", "classical_svm",
        "bilstm_maxpool", "bilstm_attention", "phobert_vanilla", "phobert_multitask",
    ]
    mat = np.zeros((len(ASPECTS), len(models_order)))
    for j, mk in enumerate(models_order):
        per_asp = cs["models"][mk]["per_aspect_joint"]
        for i, asp in enumerate(ASPECTS):
            mat[i, j] = per_asp[asp]["f1"] * 100.0

    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    im = ax.imshow(mat, cmap="Greys", aspect="auto", vmin=0, vmax=95)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_color = "#FFFFFF" if v >= 58 else "#000000"
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.0, color=txt_color, fontweight="bold" if j == 6 else "normal")

    ax.set_xticks(np.arange(len(models_order)))
    ax.set_xticklabels([MODEL_SHORT[m] for m in models_order], rotation=20, ha="right", fontsize=8.2)
    ax.set_yticks(np.arange(len(ASPECTS)))
    ax.set_yticklabels([f"{ASPECT_VI[a]} ({a})" for a in ASPECTS], fontsize=8.6)
    cbar = fig.colorbar(im, ax=ax, shrink=0.92)
    cbar.set_label("Joint F1 (%)", fontsize=9)
    ax.set_title("Bản đồ nhiệt Joint ABSA F1 (%) theo từng khía cạnh trên 07 mô hình (Tập Test)", fontsize=10.5, fontweight="bold", pad=12)
    _save(fig, "F3_03_Per_Aspect_Heatmap_BW.png")


# ---------------------------------------------------------------------------
# 11. F3_04: 2-Panel Ablation Study B&W (Preprocessing + Deep Architecture)
# ---------------------------------------------------------------------------
def make_f3_04():
    ca = _load_json(ABSA_ROOT / "outputs" / "metrics" / "classical_ablation.json")["steps"]
    cs = _load_json(ABSA_ROOT / "outputs" / "metrics" / "comparison_summary.json")
    by_name = {x["model_name"]: x for x in cs["leaderboard"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))

    s_labels = [f"Bước {s['step']}" for s in ca]
    s_ad = [s["test_summary"]["ad_micro_f1"] * 100 for s in ca]
    s_jm = [s["test_summary"]["joint_micro_f1"] * 100 for s in ca]
    s_jc = [s["test_summary"]["joint_macro_f1"] * 100 for s in ca]
    x1 = np.arange(len(s_labels))
    w = 0.25
    ax1.bar(x1 - w, s_ad, width=w, color="#FFFFFF", edgecolor="#000000", lw=0.8, label="AD Micro-F1")
    ax1.bar(x1, s_jm, width=w, color="#B8B8B8", edgecolor="#000000", lw=0.8, hatch="///", label="Joint Micro-F1")
    ax1.bar(x1 + w, s_jc, width=w, color="#4A4A4A", edgecolor="#000000", lw=0.8, label="Joint Macro-F1")
    for i, v in enumerate(s_jm):
        ax1.text(x1[i], v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax1.set_xticks(x1); ax1.set_xticklabels(s_labels, fontsize=8.3)
    ax1.set_ylim(64, 94); ax1.set_ylabel("F1-Score (%)")
    ax1.set_title("(a) Cắt bỏ tiền xử lý & đặc trưng (Tầng 1)", fontsize=9.4, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", color="#888888", linewidth=0.6); ax1.set_axisbelow(True)
    ax1.legend(loc="upper center", ncol=3, fontsize=7.0, frameon=True, edgecolor="#000000")

    arch_keys = ["bilstm_maxpool", "bilstm_attention", "phobert_vanilla", "phobert_multitask"]
    arch_lbl = ["BiLSTM\nMaxPool", "BiLSTM\n+ Attn", "PhoBERT\nVanilla CLS", "PhoBERT\nMulti-Task"]
    a_jm = [by_name[k]["joint_micro_f1"] * 100 for k in arch_keys]
    a_jc = [by_name[k]["joint_macro_f1"] * 100 for k in arch_keys]
    a_4c = [by_name[k]["macro_4class_f1"] * 100 for k in arch_keys]
    x2 = np.arange(len(arch_keys))
    ax2.bar(x2 - w, a_jm, width=w, color="#FFFFFF", edgecolor="#000000", lw=0.8, label="Joint Micro-F1")
    ax2.bar(x2, a_jc, width=w, color="#B8B8B8", edgecolor="#000000", lw=0.8, hatch="///", label="Joint Macro-F1")
    ax2.bar(x2 + w, a_4c, width=w, color="#4A4A4A", edgecolor="#000000", lw=0.8, label="4-Class Macro-F1")
    for i, v in enumerate(a_jc):
        ax2.text(x2[i], v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax2.set_xticks(x2); ax2.set_xticklabels(arch_lbl, fontsize=8.0)
    ax2.set_ylim(56, 94); ax2.set_ylabel("F1-Score (%)")
    ax2.set_title("(b) Cắt bỏ kiến trúc sâu (Tầng 2 & Tầng 3)", fontsize=9.4, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", color="#888888", linewidth=0.6); ax2.set_axisbelow(True)
    ax2.legend(loc="upper center", ncol=3, fontsize=7.0, frameon=True, edgecolor="#000000")

    fig.suptitle("Nghiên cứu cắt bỏ (Ablation Study) — Đóng góp của tiền xử lý và kiến trúc mô hình", fontsize=10.6, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "F3_04_Ablation_Study_BW.png")


# ---------------------------------------------------------------------------
# 12. F3_05: Linguistic Error Slices B&W
# ---------------------------------------------------------------------------
def make_f3_05():
    ea = _load_json(ABSA_ROOT / "outputs" / "metrics" / "error_analysis.json")
    sm = ea["slice_metrics"]
    ss = ea["slice_stats"]
    slices = [
        ("all", "Toàn bộ Test"),
        ("contrasting_clauses", "Tương phản"),
        ("contrasting_mixed_polarity", "Tương phản\nPos & Neg"),
        ("negation", "Phủ định"),
        ("multi_aspect_high", "Đa khía cạnh\n(≥ 3)"),
        ("single_aspect", "Đơn khía cạnh\n(= 1)"),
        ("teencode_heavy", "Teencode /\nSlang"),
        ("long_reviews", "Câu dài\n(> 44 từ)"),
    ]
    labels = [f"{lbl}\n(n={ss[k]['count']})" for k, lbl in slices]
    m1 = [sm[k]["classical_svm"]["joint_micro_f1"] * 100 for k, _ in slices]
    m2 = [sm[k]["bilstm_attention"]["joint_micro_f1"] * 100 for k, _ in slices]
    m3 = [sm[k]["phobert_multitask"]["joint_micro_f1"] * 100 for k, _ in slices]

    x = np.arange(len(slices))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.bar(x - w, m1, width=w, color="#FFFFFF", edgecolor="#000000", lw=0.8, hatch="...", label="Tầng 1: SVM 2-Stage")
    ax.bar(x, m2, width=w, color="#BDBDBD", edgecolor="#000000", lw=0.8, hatch="///", label="Tầng 2: BiLSTM+Attn")
    ax.bar(x + w, m3, width=w, color="#333333", edgecolor="#000000", lw=0.8, label="Tầng 3: PhoBERT-MT")
    for i, v in enumerate(m3):
        ax.text(x[i] + w, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Joint Micro-F1 (%)", fontweight="bold")
    ax.set_ylim(55, 95)
    ax.set_title("Hiệu năng Joint Micro-F1 theo các lát cắt ngôn ngữ học khó (Tập Test UIT-ViSFD)", fontsize=10.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle=":", color="#888888", linewidth=0.6); ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=3, fontsize=8.2, frameon=True, edgecolor="#000000")
    _save(fig, "F3_05_Linguistic_Error_Slices_BW.png")


# ---------------------------------------------------------------------------
# 13. F3_06: Confusion Matrix (Best Model) + 4-Type Error Taxonomy B&W
# ---------------------------------------------------------------------------
def make_f3_06():
    ea = _load_json(ABSA_ROOT / "outputs" / "metrics" / "error_analysis.json")
    cm = np.array(ea["confusion_matrices_4class"]["phobert_multitask"], dtype=float)
    cls_labels = ["None", "Negative", "Neutral", "Positive"]
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    im = ax1.imshow(cm_pct, cmap="Greys", vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            tc = "#FFFFFF" if cm_pct[i, j] >= 55 else "#000000"
            ax1.text(j, i, f"{int(cm[i, j])}\n({cm_pct[i, j]:.1f}%)", ha="center", va="center", fontsize=7.6, color=tc, fontweight="bold" if i == j else "normal")
    ax1.set_xticks(range(4)); ax1.set_xticklabels(cls_labels, fontsize=8.5)
    ax1.set_yticks(range(4)); ax1.set_yticklabels(cls_labels, fontsize=8.5)
    ax1.set_xlabel("Nhãn dự đoán"); ax1.set_ylabel("Nhãn thực tế (Gold)")
    ax1.set_title("(a) Ma trận nhầm lẫn 4×4 — PhoBERT-MT", fontsize=9.5, fontweight="bold")

    tax_models = ["classical_svm", "phobert_vanilla", "bilstm_attention", "phobert_multitask"]
    tax_names = ["SVM\n(T1)", "PhoBERT\nVanilla", "BiLSTM\n+ Attn", "PhoBERT\nMT (T3)"]
    tax = ea["error_taxonomy"]
    fn = np.array([tax[m]["counts"]["false_negative_aspect"] for m in tax_models])
    fp = np.array([tax[m]["counts"]["false_positive_aspect"] for m in tax_models])
    neu = np.array([tax[m]["counts"]["neutral_confusion"] for m in tax_models])
    flip = np.array([tax[m]["counts"]["polarity_flip_pos_neg"] for m in tax_models])
    x = np.arange(len(tax_models))
    w = 0.56
    ax2.bar(x, fn, width=w, color="#FFFFFF", edgecolor="#000000", lw=0.8, label="Bỏ sót khía cạnh (AD FN)")
    ax2.bar(x, fp, bottom=fn, width=w, color="#D4D4D4", edgecolor="#000000", lw=0.8, hatch="///", label="Dự đoán thừa (AD FP)")
    ax2.bar(x, neu, bottom=fn + fp, width=w, color="#8C8C8C", edgecolor="#000000", lw=0.8, hatch="...", label="Nhầm lớp Neutral")
    ax2.bar(x, flip, bottom=fn + fp + neu, width=w, color="#1F1F1F", edgecolor="#000000", lw=0.8, label="Lật cực tính (Pos↔Neg)")
    tots = fn + fp + neu + flip
    for i, t in enumerate(tots):
        ax2.text(i, t + 45, f"{t}\n(flip:{flip[i]})", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(tax_names, fontsize=8.3)
    ax2.set_ylabel("Số ô (Review, Aspect) sai")
    ax2.set_ylim(0, max(tots) * 1.18)
    ax2.set_title("(b) Phân rã 4 loại lỗi trên 22.240 ô Test", fontsize=9.5, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", color="#888888", linewidth=0.6); ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", fontsize=7.2, frameon=True, edgecolor="#000000")

    fig.tight_layout()
    _save(fig, "F3_06_Confusion_Matrix_Error_Tax_BW.png")


# ---------------------------------------------------------------------------
# 14. F3_07: Real XAI Attention Weights B&W (BiLSTM+Attn on Contrasting Review)
# ---------------------------------------------------------------------------
def make_f3_07():
    data = _load_json(ABSA_ROOT / "outputs" / "metrics" / "bilstm_attention_samples.json")
    sample = data["curated_challenges"][0]
    tokens = sample["tokens"]
    attn = sample["attention_weights"]

    fig, ax = plt.subplots(figsize=(9.8, 3.7))
    chosen = [("BATTERY", "BATTERY (Pin & Sạc → Positive)"), ("SCREEN", "SCREEN (Màn hình → Positive)"), ("CAMERA", "CAMERA (Camera → Negative)")]
    mat = np.array([attn[k] for k, _ in chosen])
    im = ax.imshow(mat, cmap="Greys", aspect="auto", vmin=0, vmax=max(0.55, float(mat.max())))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "#FFFFFF" if v >= 0.30 else "#000000"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.8, color=tc, fontweight="bold" if v >= 0.15 else "normal")
    ax.set_xticks(range(len(tokens))); ax.set_xticklabels(tokens, fontsize=8.8, rotation=15, ha="right")
    ax.set_yticks(range(len(chosen))); ax.set_yticklabels([lbl for _, lbl in chosen], fontsize=8.4)
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("Trọng số chú ý α", fontsize=8.5)
    ax.set_title(f"Phân phối trọng số Attention (∑α = 1,0) trên câu tương phản: “{sample['raw_text']}”", fontsize=9.8, fontweight="bold", pad=12)
    _save(fig, "F3_07_XAI_Attention_Weights_BW.png")


# ---------------------------------------------------------------------------
# 15-19. Print-Optimized Grayscale Framed Screenshots of Real Demo Apps
# ---------------------------------------------------------------------------
def _make_bw_screenshot(src: Path, dst_name: str, crop_bottom: float = 1.0):
    img = Image.open(src).convert("RGB")
    if crop_bottom < 1.0:
        img = img.crop((0, 0, img.width, int(img.height * crop_bottom)))
    gray = ImageOps.grayscale(img)
    gray = ImageEnhance.Contrast(gray).enhance(1.14)
    gray = gray.filter(ImageFilter.UnsharpMask(radius=1.0, percent=85, threshold=3))
    # Add crisp thin black print border + small white margin
    bordered = ImageOps.expand(gray, border=3, fill=0)
    bordered = ImageOps.expand(bordered, border=12, fill=255)
    out = OUT_DIR / dst_name
    bordered.save(out, dpi=(DPI, DPI))
    print(f"  [OK] {dst_name} ({out.stat().st_size // 1024} KB)")


# ---------------------------------------------------------------------------
# 20. F4_06: CascadeRouter Pareto Curve B&W (ViPulse Real Benchmark)
# ---------------------------------------------------------------------------
def make_f4_06():
    cb = _load_json(VIPULSE_ROOT / "outputs" / "metrics" / "cascade_benchmark.json")
    models = cb["models"]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))

    casc = sorted([m for m in models if m["is_cascade"]], key=lambda m: m["avg_latency_ms"])
    singles = [m for m in models if not m["is_cascade"]]

    ax.plot([m["avg_latency_ms"] for m in casc], [m["joint_micro_f1"] * 100 for m in casc], "-o", color="#000000", lw=2.0, ms=8.0, label="Đường biên CascadeRouter (Fast → Balanced → High-Acc)")
    for m in singles:
        ax.scatter([m["avg_latency_ms"]], [m["joint_micro_f1"] * 100], marker="s", s=85, facecolor="#FFFFFF", edgecolor="#000000", linewidth=1.6, zorder=5)

    offsets = {
        "classical_svm": (2.0, -0.55),
        "bilstm_attention": (1.8, -0.55),
        "phobert_multitask": (-11.5, -0.75),
        "cascade_fast": (1.6, 0.35),
        "cascade_balanced": (1.6, -0.60),
        "cascade_high_accuracy": (-11.0, 0.35),
    }
    short = {
        "classical_svm": "SVM T1\n(3,13 ms · 75,22%)",
        "bilstm_attention": "BiLSTM+Attn T2\n(9,37 ms · 81,91%)",
        "phobert_multitask": "PhoBERT-MT T3\n(54,81 ms · 84,64%)",
        "cascade_fast": "Cascade Fast\n(9,76 ms · 80,53%)",
        "cascade_balanced": "Cascade Balanced [Chọn]\n(23,55 ms · 83,20%)",
        "cascade_high_accuracy": "Cascade High-Acc\n(44,39 ms · 84,39%)",
    }
    for m in models:
        dx, dy = offsets.get(m["name"], (1.0, 0.2))
        ax.text(m["avg_latency_ms"] + dx, m["joint_micro_f1"] * 100 + dy, short.get(m["name"], m["name"]),
                fontsize=7.6, fontweight="bold" if "balanced" in m["name"] or "multitask" in m["name"] else "normal")

    ax.set_xlabel("Độ trễ suy luận trung bình (ms / mẫu)", fontweight="bold")
    ax.set_ylabel("Joint Micro-F1 (%)", fontweight="bold")
    ax.set_xlim(0, 62); ax.set_ylim(74, 86.2)
    ax.set_title("Đường biên Pareto giữa Độ trễ và Độ chính xác của CascadeRouter (Test N = 2.224)", fontsize=10.4, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", color="#888888", linewidth=0.6)
    # Legend proxy for singles
    sq = plt.Line2D([0], [0], marker="s", color="w", label="Mô hình độc lập (T1 / T2 / T3)", markerfacecolor="#FFFFFF", markeredgecolor="#000000", markeredgewidth=1.4, markersize=8)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [sq], labels + ["Mô hình độc lập (T1 / T2 / T3)"], loc="lower right", fontsize=8.0, frameon=True, edgecolor="#000000")
    _save(fig, "F4_06_Cascade_Pareto_BW.png")


def main():
    print("Generating 20 print-first B&W 300 DPI assets...")
    make_f1_01()
    make_f2_01()
    make_f2_02()
    make_f2_03()
    make_f2_04()
    make_f2_05()
    make_f2_06()
    make_f3_01()
    make_f3_02()
    make_f3_03()
    make_f3_04()
    make_f3_05()
    make_f3_06()
    make_f3_07()
    _make_bw_screenshot(ABSA_ROOT / "outputs" / "screenshots" / "ui_tab1_comparison.png", "F4_01_Demo_Streamlit_Tab1_Comparison_BW.png")
    _make_bw_screenshot(ABSA_ROOT / "outputs" / "screenshots" / "ui_tab2_attention.png", "F4_02_Demo_Streamlit_Tab2_Attention_BW.png")
    _make_bw_screenshot(VIPULSE_ROOT / "outputs" / "qa_screenshots" / "qa_view1_dashboard.png", "F4_03_Demo_ViPulse_Dashboard_BW.png")
    _make_bw_screenshot(VIPULSE_ROOT / "outputs" / "qa_screenshots" / "qa_view2_hidden_complaints.png", "F4_04_Demo_ViPulse_HiddenTrap_BW.png")
    _make_bw_screenshot(VIPULSE_ROOT / "outputs" / "qa_screenshots" / "qa_view6_analyzer_roi.png", "F4_05_Demo_ViPulse_Live_ROI_BW.png")
    make_f4_06()
    print(f"ALL DONE! Total images in {OUT_DIR}: {len(list(OUT_DIR.glob('*.png')))}")


if __name__ == "__main__":
    main()
