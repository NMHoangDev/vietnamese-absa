#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the academic 16-slide Vietnamese ABSA (UIT-ViSFD) PowerPoint presentation.

Generates:
    presentation/Vietnamese_ABSA_Presentation.pptx
And optionally renders 1920x1080 PNG slide previews via Microsoft PowerPoint COM:
    presentation/slide_previews/slide_01.png .. slide_16.png

Usage:
    python scripts/build_slides.py
    python scripts/build_slides.py --render-previews
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.util import Inches, Pt

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
SCREENSHOTS_DIR = PROJECT_ROOT / "outputs" / "screenshots"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PRES_DIR = PROJECT_ROOT / "presentation"
PREVIEWS_DIR = PRES_DIR / "slide_previews"
OUTPUT_PPTX = PRES_DIR / "Vietnamese_ABSA_Presentation.pptx"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
FONT_FAMILY = "Montserrat"
TOTAL_SLIDES = 16

# ---------------------------------------------------------------------------
# Superdesign Academic AI Color Palette
# ---------------------------------------------------------------------------
C_NAVY = RGBColor(0x0F, 0x17, 0x2A)          # #0F172A Deep Slate Navy
C_NAVY_CARD = RGBColor(0x1E, 0x29, 0x3B)     # #1E293B Dark Surface Card
C_NAVY_BORDER = RGBColor(0x33, 0x41, 0x55)   # #334155 Dark Card Border
C_INDIGO = RGBColor(0x1E, 0x3A, 0x8A)        # #1E3A8A Primary Academic Indigo
C_INDIGO_MID = RGBColor(0x25, 0x4E, 0xB8)    # #254EB8 Secondary Indigo
C_INDIGO_LIGHT = RGBColor(0xEE, 0xF2, 0xFF)  # #EEF2FF Soft Indigo Tint
C_INDIGO_BORDER = RGBColor(0xC7, 0xD2, 0xFE) # #C7D2FE Indigo Border
C_TEAL = RGBColor(0x0D, 0x94, 0x88)          # #0D9488 Accent Teal
C_TEAL_DARK = RGBColor(0x0F, 0x76, 0x6E)     # #0F766E Deep Teal
C_TEAL_LIGHT = RGBColor(0xF0, 0xFD, 0xFA)    # #F0FDFA Soft Teal Tint
C_TEAL_BORDER = RGBColor(0x99, 0xF6, 0xE4)   # #99F6E4 Teal Border

C_CANVAS = RGBColor(0xF8, 0xFA, 0xFC)        # #F8FAFC Clean Light Canvas
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)         # #FFFFFF Pure White Card
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)        # #CBD5E1 Subtle Card Border
C_DIVIDER = RGBColor(0xE2, 0xE8, 0xF0)       # #E2E8F0 Inner Divider
C_ROW_ALT = RGBColor(0xF8, 0xFA, 0xFC)       # #F8FAFC Zebra Table Row

C_BODY = RGBColor(0x33, 0x41, 0x55)          # #334155 Slate Body Text
C_MUTED = RGBColor(0x64, 0x74, 0x8B)         # #64748B Muted Caption/Footer
C_DARK_TEXT = RGBColor(0xF8, 0xFA, 0xFC)     # #F8FAFC Crisp White on Navy
C_DARK_SUB = RGBColor(0xCB, 0xD5, 0xE1)      # #CBD5E1 Subtitle on Navy

# Semantic Polarity Pills
C_POS_FG = RGBColor(0x15, 0x80, 0x3D)        # #15803D Positive Text
C_POS_BG = RGBColor(0xDC, 0xFC, 0xE7)        # #DCFCE7 Positive Fill
C_POS_BD = RGBColor(0x86, 0xEF, 0xAC)        # #86EFAC Positive Border

C_NEU_FG = RGBColor(0xB4, 0x53, 0x09)        # #B45309 Neutral Text
C_NEU_BG = RGBColor(0xFE, 0xF3, 0xC7)        # #FEF3C7 Neutral Fill
C_NEU_BD = RGBColor(0xFC, 0xD3, 0x4D)        # #FCD34D Neutral Border

C_NEG_FG = RGBColor(0xB9, 0x1C, 0x1C)        # #B91C1C Negative Text
C_NEG_BG = RGBColor(0xFE, 0xE2, 0xE2)        # #FEE2E2 Negative Fill
C_NEG_BD = RGBColor(0xFC, 0xA5, 0xA5)        # #FCA5A5 Negative Border

C_SLATE_BADGE = RGBColor(0x47, 0x55, 0x69)   # #475569 Tier 1 Slate


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------
def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_project_metrics() -> Dict[str, Any]:
    return {
        "summary": load_json(METRICS_DIR / "comparison_summary.json"),
        "ablation": load_json(METRICS_DIR / "classical_ablation.json"),
        "errors": load_json(METRICS_DIR / "error_analysis.json"),
        "eda": load_json(DATA_PROCESSED_DIR / "eda_stats.json"),
    }


def pct(val: float, decimals: int = 2) -> str:
    return f"{val * 100:.{decimals}f}%"


# ---------------------------------------------------------------------------
# Low-Level PPTX & XML Styling Helpers
# ---------------------------------------------------------------------------
def set_theme_font_montserrat(prs: Presentation) -> None:
    """Enforce Montserrat in the slide master theme major/minor fonts."""
    try:
        master = prs.slide_masters[0]
        theme_part = None
        for rel in master.part.rels.values():
            if "theme" in rel.reltype:
                theme_part = rel.target_part
                break
        if theme_part is None:
            return
        theme_el = parse_xml(theme_part.blob)
        for tag in ("a:latin", "a:ea", "a:cs"):
            for node in theme_el.xpath(f".//{tag}"):
                node.set("typeface", FONT_FAMILY)
        from lxml import etree

        theme_part._blob = etree.tostring(
            theme_el, xml_declaration=True, encoding="UTF-8", standalone=True
        )
    except Exception:
        pass


def disable_shadow(shape) -> None:
    shape.shadow.inherit = False
    spPr = shape._element.spPr
    for eff in list(spPr.findall(qn("a:effectLst"))):
        spPr.remove(eff)
    spPr.append(parse_xml(f"<a:effectLst {nsdecls('a')}/>"))


def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def set_run_style(
    run,
    size: float = 13.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = C_BODY,
    font_name: str = FONT_FAMILY,
) -> None:
    run.font.name = font_name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    # Also ensure East Asian / Complex Script fonts stay Montserrat
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = parse_xml(f'<{tag} {nsdecls("a")} typeface="{font_name}"/>')
            rPr.append(el)
        else:
            el.set("typeface", font_name)


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: Optional[RGBColor] = None,
    border_color: Optional[RGBColor] = None,
    border_pt: float = 0.9,
    rounded: bool = False,
    radius: float = 0.06,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = radius
    if fill_color is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_color
    else:
        shp.fill.background()
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    disable_shadow(shp)
    return shp


def add_oval(
    slide,
    left: float,
    top: float,
    diameter: float,
    fill_color: RGBColor,
    text: str = "",
    text_color: RGBColor = C_WHITE,
    font_size: float = 11.0,
):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.OVAL, Inches(left), Inches(top), Inches(diameter), Inches(diameter)
    )
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    shp.line.fill.background()
    disable_shadow(shp)
    if text:
        tf = shp.text_frame
        tf.word_wrap = False
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = text
        set_run_style(r, size=font_size, bold=True, color=text_color)
    return shp


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    size: float = 13.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = C_BODY,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    margin: Tuple[float, float, float, float] = (0.04, 0.04, 0.02, 0.02),
    line_spacing: float = 1.15,
):
    tb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin[0])
    tf.margin_right = Inches(margin[1])
    tf.margin_top = Inches(margin[2])
    tf.margin_bottom = Inches(margin[3])
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = text
        set_run_style(r, size=size, bold=bold, italic=italic, color=color)
    return tb


def add_rich_paragraphs(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: Sequence[Sequence[Tuple[str, bool, Optional[RGBColor]]]],
    size: float = 13.0,
    default_color: RGBColor = C_BODY,
    line_spacing: float = 1.15,
    space_after: float = 5.0,
    bullet_prefix: Optional[str] = "▪  ",
    bullet_color: RGBColor = C_TEAL,
    margin: Tuple[float, float, float, float] = (0.05, 0.05, 0.03, 0.03),
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    """Add multi-paragraph rich text with optional colored bullets and bold spans."""
    tb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin[0])
    tf.margin_right = Inches(margin[1])
    tf.margin_top = Inches(margin[2])
    tf.margin_bottom = Inches(margin[3])

    for idx, spans in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        if bullet_prefix:
            rb = p.add_run()
            rb.text = bullet_prefix
            set_run_style(rb, size=size, bold=True, color=bullet_color)
        for text, is_bold, col in spans:
            r = p.add_run()
            r.text = text
            set_run_style(
                r, size=size, bold=is_bold, color=col if col is not None else default_color
            )
    return tb


def add_pill(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    fg: RGBColor,
    bg: RGBColor,
    bd: Optional[RGBColor] = None,
    size: float = 11.0,
    bold: bool = True,
    align: PP_ALIGN = PP_ALIGN.CENTER,
):
    shp = add_rect(
        slide,
        left,
        top,
        width,
        height,
        fill_color=bg,
        border_color=bd,
        border_pt=0.9 if bd else 0.0,
        rounded=True,
        radius=0.38,
    )
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    set_run_style(r, size=size, bold=bold, color=fg)
    return shp


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: Optional[str] = None,
    accent_color: Optional[RGBColor] = None,
    fill_color: RGBColor = C_WHITE,
    border_color: RGBColor = C_BORDER,
    title_color: RGBColor = C_NAVY,
    title_size: float = 13.5,
):
    """Add a clean Superdesign surface card with optional top/left accent and title."""
    card = add_rect(
        slide,
        left,
        top,
        width,
        height,
        fill_color=fill_color,
        border_color=border_color,
        border_pt=0.85,
        rounded=True,
        radius=0.035,
    )
    if accent_color is not None:
        add_rect(
            slide,
            left + 0.06,
            top + 0.01,
            width - 0.12,
            0.055,
            fill_color=accent_color,
            border_color=None,
            rounded=False,
        )
    if title:
        add_textbox(
            slide,
            left + 0.16,
            top + (0.12 if accent_color else 0.10),
            width - 0.32,
            0.34,
            text=title,
            size=title_size,
            bold=True,
            color=title_color,
            margin=(0.0, 0.0, 0.0, 0.0),
        )
    return card


def add_picture_fit(
    slide,
    img_path: Path,
    box_left: float,
    box_top: float,
    box_w: float,
    box_h: float,
    pad: float = 0.04,
    border_color: Optional[RGBColor] = None,
) -> Tuple[float, float, float, float]:
    """Embed an image inside a target box preserving exact aspect ratio (NEVER stretched)."""
    if not img_path.exists():
        raise FileNotFoundError(f"Required image not found: {img_path}")
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    ratio = px_w / float(px_h)

    avail_w = max(0.1, box_w - 2 * pad)
    avail_h = max(0.1, box_h - 2 * pad)

    if avail_w / avail_h > ratio:
        draw_h = avail_h
        draw_w = draw_h * ratio
    else:
        draw_w = avail_w
        draw_h = draw_w / ratio

    draw_left = box_left + (box_w - draw_w) / 2.0
    draw_top = box_top + (box_h - draw_h) / 2.0

    pic = slide.shapes.add_picture(
        str(img_path),
        Inches(draw_left),
        Inches(draw_top),
        width=Inches(draw_w),
        height=Inches(draw_h),
    )
    if border_color is not None:
        pic.line.color.rgb = border_color
        pic.line.width = Pt(0.75)
    return draw_left, draw_top, draw_w, draw_h


def set_cell_border(cell, color_hex: str = "E2E8F0", width_emu: int = 6350) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        for old in list(tcPr.findall(qn(f"a:{edge}"))):
            tcPr.remove(old)
        ln = parse_xml(
            f'<a:{edge} {nsdecls("a")} w="{width_emu}" cap="flat" cmpd="sng" algn="ctr">'
            f'  <a:solidFill><a:srgbClr val="{color_hex}"/></a:solidFill>'
            f"</a:{edge}>"
        )
        tcPr.append(ln)


def add_styled_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float],
    font_size: float = 10.5,
    header_size: float = 10.5,
    highlight_rows: Optional[Dict[int, Tuple[RGBColor, RGBColor, bool]]] = None,
    col_aligns: Optional[Sequence[PP_ALIGN]] = None,
    header_fill: RGBColor = C_INDIGO,
):
    """Create a crisp academic table with Montserrat font & clean borders."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tbl = shape.table

    # Disable PowerPoint ugly default banding styles so our explicit colors shine
    tblPr = tbl._tbl.tblPr
    for attr in ("bandRow", "firstRow", "lastRow", "bandCol"):
        tblPr.set(attr, "0")

    scale = width / sum(col_widths)
    for c_idx, cw in enumerate(col_widths):
        tbl.columns[c_idx].width = Inches(cw * scale)

    row_h_header = min(0.36, height / n_rows * 1.15)
    row_h_body = (height - row_h_header) / max(1, len(rows))
    tbl.rows[0].height = Inches(row_h_header)
    for r_idx in range(1, n_rows):
        tbl.rows[r_idx].height = Inches(row_h_body)

    # Header cells
    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_fill
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.02)
        cell.margin_bottom = Inches(0.02)
        set_cell_border(cell, "1E3A8A", 6350)
        p = cell.text_frame.paragraphs[0]
        p.alignment = col_aligns[c_idx] if col_aligns else (
            PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
        )
        r = p.add_run()
        r.text = h_text
        set_run_style(r, size=header_size, bold=True, color=C_WHITE)

    # Body cells
    hl_map = highlight_rows or {}
    for r_i, row_vals in enumerate(rows):
        hl = hl_map.get(r_i)
        bg = hl[0] if hl else (C_WHITE if r_i % 2 == 0 else C_ROW_ALT)
        fg_default = hl[1] if hl else C_BODY
        row_bold = hl[2] if hl else False

        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_i + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            set_cell_border(cell, "CBD5E1", 6350)
            p = cell.text_frame.paragraphs[0]
            p.alignment = col_aligns[c_idx] if col_aligns else (
                PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            )
            r = p.add_run()
            r.text = str(val)
            is_b = row_bold or (c_idx == 0)
            col_c = fg_default
            if isinstance(val, str) and val.startswith("+") and "%" in val and not hl:
                col_c = C_POS_FG
                is_b = True
            elif isinstance(val, str) and val.startswith("−") and "%" in val and not hl:
                col_c = C_NEG_FG
            set_run_style(r, size=font_size, bold=is_b, color=col_c)
    return shape


def set_speaker_notes(slide, notes_text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.clear()
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = notes_text.strip()
    set_run_style(r, size=11.0, bold=False, color=C_BODY)


def apply_content_chrome(
    slide, slide_num: int, section_tag: str, title: str
) -> None:
    """Consistent Superdesign header bar + subtle footer for Slides 2..15."""
    set_slide_bg(slide, C_CANVAS)

    # Top thin dual-color academic bar
    add_rect(slide, 0.0, 0.0, 9.8, 0.07, fill_color=C_INDIGO)
    add_rect(slide, 9.8, 0.0, 3.533, 0.07, fill_color=C_TEAL)

    # Section tag pill
    tag_w = min(3.4, max(1.8, len(section_tag) * 0.105 + 0.35))
    add_pill(
        slide,
        0.48,
        0.16,
        tag_w,
        0.26,
        section_tag,
        fg=C_INDIGO,
        bg=C_INDIGO_LIGHT,
        bd=C_INDIGO_BORDER,
        size=9.5,
        bold=True,
    )

    # Slide Title
    add_textbox(
        slide,
        0.48,
        0.44,
        12.37,
        0.46,
        text=title,
        size=20.0,
        bold=True,
        color=C_NAVY,
        valign=MSO_ANCHOR.MIDDLE,
        margin=(0.0, 0.0, 0.0, 0.0),
    )

    # Crisp header divider
    add_rect(slide, 0.48, 0.96, 12.37, 0.018, fill_color=C_DIVIDER)

    # Subtle footer divider & text
    add_rect(slide, 0.48, 7.05, 12.37, 0.014, fill_color=C_DIVIDER)
    add_textbox(
        slide,
        0.48,
        7.10,
        9.6,
        0.30,
        text="Đồ án Cuối kỳ NLP  ·  Vietnamese ABSA trên UIT-ViSFD (Thuần NLP 3 Tầng Kiến trúc)",
        size=9.5,
        color=C_MUTED,
        valign=MSO_ANCHOR.MIDDLE,
        margin=(0.0, 0.0, 0.0, 0.0),
    )
    add_pill(
        slide,
        11.82,
        7.11,
        1.03,
        0.26,
        f"{slide_num:02d} / {TOTAL_SLIDES:02d}",
        fg=C_INDIGO,
        bg=C_INDIGO_LIGHT,
        bd=C_INDIGO_BORDER,
        size=9.5,
        bold=True,
    )


def add_kpi_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    value: str,
    label: str,
    accent: RGBColor,
    dark: bool = False,
    sublabel: Optional[str] = None,
    val_size: float = 23.0,
):
    bg = C_NAVY_CARD if dark else C_WHITE
    bd = C_NAVY_BORDER if dark else C_BORDER
    val_col = C_DARK_TEXT if dark else C_NAVY
    lbl_col = C_DARK_SUB if dark else C_BODY
    sub_col = C_TEAL_BORDER if dark else C_MUTED

    add_rect(
        slide,
        left,
        top,
        width,
        height,
        fill_color=bg,
        border_color=bd,
        border_pt=0.9,
        rounded=True,
        radius=0.06,
    )
    add_rect(slide, left + 0.08, top + 0.01, width - 0.16, 0.055, fill_color=accent)

    add_textbox(
        slide,
        left + 0.14,
        top + 0.11,
        width - 0.28,
        0.42,
        text=value,
        size=val_size,
        bold=True,
        color=accent if not dark else val_col,
        valign=MSO_ANCHOR.MIDDLE,
        margin=(0.0, 0.0, 0.0, 0.0),
    )
    add_textbox(
        slide,
        left + 0.14,
        top + 0.52,
        width - 0.28,
        0.26 if sublabel else (height - 0.56),
        text=label,
        size=11.0,
        bold=True,
        color=lbl_col,
        margin=(0.0, 0.0, 0.0, 0.0),
        line_spacing=1.1,
    )
    if sublabel:
        add_textbox(
            slide,
            left + 0.14,
            top + 0.76,
            width - 0.28,
            height - 0.80,
            text=sublabel,
            size=9.5,
            color=sub_col,
            margin=(0.0, 0.0, 0.0, 0.0),
            line_spacing=1.08,
        )


# ---------------------------------------------------------------------------
# Slide Builders (1 .. 16)
# ---------------------------------------------------------------------------
def build_slide_01_cover(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_NAVY)

    # Refined geometric Navy/Indigo/Teal architectural accents on the right
    add_rect(slide, 10.65, 0.0, 2.683, 7.5, fill_color=RGBColor(0x13, 0x20, 0x3A))
    add_rect(slide, 11.45, 0.0, 1.883, 4.1, fill_color=C_INDIGO)
    add_rect(slide, 12.15, 3.6, 1.183, 3.9, fill_color=C_TEAL_DARK)
    add_rect(slide, 10.65, 0.0, 0.06, 7.5, fill_color=C_TEAL)
    # Subtle top bar
    add_rect(slide, 0.0, 0.0, 10.65, 0.08, fill_color=C_TEAL)

    # Top course badge
    add_pill(
        slide,
        0.65,
        0.58,
        5.55,
        0.38,
        "ĐỒ ÁN CUỐI KỲ  ·  XỬ LÝ NGÔN NGỮ TỰ NHIÊN (NLP)",
        fg=C_WHITE,
        bg=C_TEAL,
        size=10.5,
        bold=True,
    )

    # Main Title (sized for exact 2 crisp lines with zero overlap)
    add_textbox(
        slide,
        0.65,
        1.16,
        9.75,
        1.20,
        text="Phân tích Cảm xúc theo Khía cạnh Tiếng Việt\n(Vietnamese ABSA) trên Bộ dữ liệu UIT-ViSFD",
        size=25.0,
        bold=True,
        color=C_DARK_TEXT,
        line_spacing=1.22,
        margin=(0.0, 0.0, 0.0, 0.0),
    )

    # Subtitle
    add_textbox(
        slide,
        0.65,
        2.52,
        9.65,
        0.72,
        text="Tiếp cận Thuần NLP qua 3 Tầng Kiến trúc (Không dùng LLM API):\nHọc máy Cổ điển TF-IDF  ·  BiLSTM + Aspect Attention  ·  PhoBERT-v2 Đa nhiệm",
        size=14.2,
        color=C_DARK_SUB,
        line_spacing=1.28,
        margin=(0.0, 0.0, 0.0, 0.0),
    )

    # Teal accent divider
    add_rect(slide, 0.65, 3.44, 2.2, 0.06, fill_color=C_TEAL)

    # 4 Hero KPI cards
    best_f1 = pct(m["summary"]["models"]["phobert_multitask"]["summary"]["joint_micro_f1"])
    total_n = f"{m['eda']['total_samples']:,}"
    kpis = [
        (total_n, "Đánh giá UIT-ViSFD", "7,786 / 1,112 / 2,224 · 0 Leakage", C_TEAL),
        ("7 Mô hình", "3 Tầng Thuần NLP", "SVM · BiLSTM · PhoBERT + ViT5", RGBColor(0x60, 0xA5, 0xFA)),
        (best_f1, "Joint Micro-F1 (Test)", "+9.42% vs Tầng 1 · p ≪ 0.001", RGBColor(0x34, 0xD3, 0x99)),
        ("55 / 55", "Kiểm thử Tự động", "100% PASS · 39 tệp .py sạch", RGBColor(0xFB, 0xBF, 0x24)),
    ]
    kw = 2.34
    gap = 0.16
    for i, (val, lbl, sub, acc) in enumerate(kpis):
        add_kpi_card(
            slide,
            0.65 + i * (kw + gap),
            3.78,
            kw,
            1.38,
            val,
            lbl,
            accent=acc,
            dark=True,
            sublabel=sub,
            val_size=24.0,
        )

    # Clean editable student metadata bar (exact 2 crisp lines)
    add_rect(
        slide,
        0.65,
        5.50,
        9.84,
        1.14,
        fill_color=C_NAVY_CARD,
        border_color=C_NAVY_BORDER,
        border_pt=0.9,
        rounded=True,
        radius=0.06,
    )
    add_rich_paragraphs(
        slide,
        0.84,
        5.68,
        9.50,
        0.82,
        items=[
            [
                ("Sinh viên thực hiện: ", True, C_TEAL_BORDER),
                ("[Họ và tên sinh viên]   ", False, C_DARK_TEXT),
                ("|   MSSV: ", True, C_TEAL_BORDER),
                ("[Mã số sinh viên]   ", False, C_DARK_TEXT),
                ("|   Lớp: ", True, C_TEAL_BORDER),
                ("[Mã lớp học phần]", False, C_DARK_TEXT),
            ],
            [
                ("Giảng viên hướng dẫn: ", True, C_TEAL_BORDER),
                ("[Họ tên Giảng viên]   ", False, C_DARK_TEXT),
                ("|   Môn học: ", True, C_TEAL_BORDER),
                ("Xử lý Ngôn ngữ Tự nhiên (NLP)   ", False, C_DARK_TEXT),
                ("|   Năm học: ", True, C_TEAL_BORDER),
                ("2025–2026", False, C_DARK_TEXT),
            ],
        ],
        size=11.0,
        default_color=C_DARK_TEXT,
        bullet_prefix=None,
        line_spacing=1.40,
        space_after=4.0,
    )

    # Right sidebar clean framed summary card (never crosses color seam)
    add_rect(
        slide,
        10.90,
        4.12,
        2.16,
        2.52,
        fill_color=C_NAVY,
        border_color=C_TEAL,
        border_pt=1.2,
        rounded=True,
        radius=0.08,
    )
    add_textbox(
        slide,
        11.08,
        4.28,
        1.82,
        2.22,
        text="UIT-ViSFD\n10 Khía cạnh\n× 4 Nhãn\n────────\nThuần NLP\nXAI Attention\nStreamlit Live",
        size=12.0,
        bold=True,
        color=C_DARK_TEXT,
        align=PP_ALIGN.LEFT,
        line_spacing=1.32,
        margin=(0.0, 0.0, 0.0, 0.0),
    )

    set_speaker_notes(
        slide,
        "Kính chào quý Thầy Cô Hội đồng. Nhóm xin trình bày đồ án cuối kỳ NLP: "
        "Phân tích Cảm xúc theo Khía cạnh Tiếng Việt (Vietnamese ABSA) trên bộ dữ liệu chuẩn UIT-ViSFD "
        "theo hướng tiếp cận hoàn toàn thuần NLP (không gọi LLM API), tiến hóa qua 3 tầng kiến trúc với 7 mô hình. "
        "Điểm nhấn: 11,122 đánh giá không rò rỉ dữ liệu, đạt 84.64% Joint Micro-F1 (+9.42% so với Tầng 1) và 55/55 kiểm thử tự động PASS.",
    )


def build_slide_02_problem(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_content_chrome(
        slide,
        2,
        "01 · ĐẶT VẤN ĐỀ & BÀI TOÁN",
        "Đặt vấn đề, 5 Thách thức Tiếng Việt & Phát biểu Toán học",
    )

    # Left Card: 5 Vietnamese NLP Challenges
    add_card(
        slide,
        0.48,
        1.14,
        6.45,
        5.76,
        title="5 Đặc thù Ngôn ngữ học Cốt lõi của ABSA Tiếng Việt",
        accent_color=C_INDIGO,
    )

    challenges = [
        (
            "1",
            "Ranh giới từ ghép (Word Boundary)",
            "Tiếng Việt đơn lập: màn_hình, điện_thoại, sạc_nhanh mang nghĩa hoàn chỉnh khác âm tiết rời.",
        ),
        (
            "2",
            "Teencode, kéo dài & dấu thanh (70.66%)",
            "Tràn ngập ko, k, đc, sài, tgdd, đẹpppppp, quáaaaa, dấu kiểu cũ hoà/thuỷ và emoji.",
        ),
        (
            "3",
            "Mệnh đề tương phản trái chiều (24.52%)",
            "Liên từ nhưng, song, tuy nhiên tạo khen/chê đối lập trong cùng 1 câu (Polarity Bleed).",
        ),
        (
            "4",
            "Phủ định & thành ngữ tiếng Việt (63.35%)",
            "Đảo nghĩa tính từ (không hề mượt) hoặc phủ định kép khen (thứ 2 thì k ở đâu thứ nhất).",
        ),
        (
            "5",
            "Mất cân bằng lớp kép (Dual Imbalance)",
            "Nhãn Neutral chỉ chiếm 12.1%; khía cạnh hiếm STORAGE lệch None:Active tới 83.26 : 1.",
        ),
    ]
    y_cursor = 1.66
    for num, head, desc in challenges:
        add_oval(slide, 0.68, y_cursor + 0.06, 0.36, C_TEAL if int(num) % 2 == 0 else C_INDIGO, num, font_size=11.5)
        add_rich_paragraphs(
            slide,
            1.14,
            y_cursor,
            5.62,
            0.94,
            items=[
                [(head, True, C_NAVY)],
                [(desc, False, C_BODY)],
            ],
            size=12.5,
            bullet_prefix=None,
            line_spacing=1.15,
            space_after=2.0,
            margin=(0.02, 0.02, 0.0, 0.0),
        )
        if num != "5":
            add_rect(slide, 1.14, y_cursor + 0.94, 5.55, 0.012, fill_color=C_DIVIDER)
        y_cursor += 1.03

    # Right Top Card: Contrasting Example
    add_card(
        slide,
        7.12,
        1.14,
        5.73,
        2.16,
        title="Ví dụ Điển hình: Cảm xúc Trái chiều Nội câu",
        accent_color=C_TEAL,
    )
    add_rect(
        slide,
        7.30,
        1.60,
        5.37,
        0.50,
        fill_color=C_INDIGO_LIGHT,
        border_color=C_INDIGO_BORDER,
        rounded=True,
        radius=0.14,
    )
    add_textbox(
        slide,
        7.36,
        1.62,
        5.25,
        0.46,
        text="“Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ”",
        size=12.2,
        bold=True,
        italic=True,
        color=C_INDIGO,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    # 3 semantic polarity pills (all single-line)
    add_pill(slide, 7.30, 2.22, 1.72, 0.38, "BATTERY · Positive", C_POS_FG, C_POS_BG, C_POS_BD, size=9.8)
    add_pill(slide, 9.10, 2.22, 1.68, 0.38, "SCREEN · Positive", C_POS_FG, C_POS_BG, C_POS_BD, size=9.8)
    add_pill(slide, 10.86, 2.22, 1.81, 0.38, "CAMERA · Negative", C_NEG_FG, C_NEG_BG, C_NEG_BD, size=9.8)

    add_textbox(
        slide,
        7.30,
        2.70,
        5.37,
        0.48,
        text="7 khía cạnh còn lại = None. Gán 1 nhãn chung cho cả câu làm mất hoàn toàn tín hiệu chi tiết theo từng bộ phận sản phẩm.",
        size=11.0,
        color=C_MUTED,
        line_spacing=1.15,
    )

    # Right Bottom Card: Mathematical Formulation
    add_card(
        slide,
        7.12,
        3.46,
        5.73,
        3.44,
        title="Phát biểu Toán học (10 Khía cạnh × 4 Nhãn)",
        accent_color=C_INDIGO,
    )
    add_rect(
        slide,
        7.30,
        3.94,
        5.37,
        0.54,
        fill_color=C_NAVY,
        rounded=True,
        radius=0.10,
    )
    add_textbox(
        slide,
        7.38,
        3.97,
        5.21,
        0.48,
        text="f_θ : X = (w₁, …, w_T)  ↦  ŷ = (ŷ₁, …, ŷ₁₀) ∈ {0, 1, 2, 3}¹⁰",
        size=12.0,
        bold=True,
        color=C_DARK_TEXT,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_rich_paragraphs(
        slide,
        7.28,
        4.58,
        5.42,
        2.22,
        items=[
            [("Tập 10 khía cạnh A: ", True, C_NAVY), ("BATTERY, CAMERA, DESIGN, FEATURES, GENERAL, PERFORMANCE, PRICE, SCREEN, SER&ACC, STORAGE.", False, C_BODY)],
            [("Tác vụ 1 — AD (Phát hiện Khía cạnh): ", True, C_INDIGO), ("Nhị phân đa nhãn z_a = I(y_a > 0) ∈ {0, 1}¹⁰.", False, C_BODY)],
            [("Tác vụ 2 — SP (Cực tính): ", True, C_INDIGO), ("Phân loại 3 lớp {Neg, Neu, Pos} trên các cặp active.", False, C_BODY)],
            [("Tác vụ 3 — Joint ABSA ★: ", True, C_TEAL_DARK), ("Khớp chính xác bộ ba (i, a, p) — độ đo chuẩn SemEval / VLSP.", False, C_BODY)],
        ],
        size=11.5,
        line_spacing=1.15,
        space_after=4.0,
    )

    set_speaker_notes(
        slide,
        "Slide 2 trình bày động lực và 5 đặc thù ngôn ngữ học của tiếng Việt trên bình luận TMĐT: từ ghép, teencode 70.66%, "
        "mệnh đề tương phản trái chiều 24.52%, phủ định/thành ngữ 63.35%, và mất cân bằng lớp kép (Neutral 12.1%, STORAGE 83.26:1). "
        "Chỉ vào ví dụ 'Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ' để chứng minh phân loại cấp câu thất bại, rồi chốt bài toán toán học 10 khía cạnh × 4 nhãn với 3 tác vụ AD, SP và Joint ABSA.",
    )


def build_slide_03_eda(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_content_chrome(
        slide,
        3,
        "02 · DỮ LIỆU & EDA",
        "Bộ dữ liệu UIT-ViSFD & Khám phá Ngôn ngữ học (EDA)",
    )

    eda = m["eda"]
    tr = eda["splits"]["train"]["count"]
    dv = eda["splits"]["dev"]["count"]
    te = eda["splits"]["test"]["count"]

    # Top 4 KPI cards
    kpis = [
        (f"{tr:,} / {dv:,} / {te:,}", "Split Train / Dev / Test", "Tổng 11,122 mẫu · 0 Exact Leakage", C_INDIGO),
        (f"{eda['linguistic_phenomena']['teencode_pct']:.2f}%", "Chứa Teencode / Slang", "7,859 mẫu (ko, ok, k, đc, sài, tgdd)", C_TEAL),
        (f"{eda['aspects_per_review']['mixed_pos_and_neg_pct']:.2f}%", "Trái chiều Pos & Neg", "TB 3.05 khía cạnh/câu · 85.21% ≥ 2", C_NEU_FG),
        (f"{eda['aspect_distribution']['STORAGE']['none_to_active_ratio']:.2f} : 1", "Lệch cực đoan STORAGE", "Chỉ 132 mẫu (1.19%) · 27 mẫu Test", C_NEG_FG),
    ]
    kw = 2.96
    gap = 0.176
    for i, (val, lbl, sub, acc) in enumerate(kpis):
        add_kpi_card(
            slide,
            0.48 + i * (kw + gap),
            1.12,
            kw,
            1.08,
            val,
            lbl,
            accent=acc,
            dark=False,
            sublabel=sub,
            val_size=20.0 if i == 0 else 22.0,
        )

    # Center Hero Card with real EDA figure
    add_card(slide, 0.48, 2.34, 12.37, 3.88, fill_color=C_WHITE, border_color=C_BORDER)
    add_picture_fit(
        slide,
        FIGURES_DIR / "eda_aspect_polarity_dist.png",
        0.58,
        2.40,
        12.17,
        3.76,
        pad=0.04,
    )

    # Bottom insight strip
    add_rect(
        slide,
        0.48,
        6.34,
        12.37,
        0.58,
        fill_color=C_INDIGO_LIGHT,
        border_color=C_INDIGO_BORDER,
        rounded=True,
        radius=0.14,
    )
    add_rect(slide, 0.48, 6.34, 0.09, 0.58, fill_color=C_INDIGO)
    add_rich_paragraphs(
        slide,
        0.68,
        6.39,
        12.05,
        0.48,
        items=[
            [
                ("Độ dài câu: ", True, C_INDIGO),
                ("p50 = 30 từ, p99 = 108 từ (max_len = 128 phủ 99.65%)   |   ", False, C_BODY),
                ("Đặc thù khía cạnh: ", True, C_INDIGO),
                ("FEATURES thiên Negative (2,351) · PRICE thiên Neutral (1,608)   |   ", False, C_BODY),
                ("170 mẫu {OTHERS}", True, C_TEAL_DARK),
                (" = vector [0]¹⁰ (chống ảo giác).", False, C_BODY),
            ]
        ],
        size=11.5,
        bullet_prefix=None,
        valign=MSO_ANCHOR.MIDDLE,
        margin=(0.0, 0.0, 0.0, 0.0),
    )

    set_speaker_notes(
        slide,
        "UIT-ViSFD chính thức gồm 11,122 đánh giá (7,786 Train / 1,112 Dev / 2,224 Test), kiểm định 0 trùng lặp chuỗi gốc giữa 3 tập. "
        "Biểu đồ cho thấy 33,910 lượt đề cập khía cạnh: Positive 56.4%, Negative 31.5%, Neutral chỉ 12.1%. "
        "70.66% câu có teencode, 24.52% trộn cả Pos và Neg, đặc biệt STORAGE cực hiếm 83.26:1 (chỉ 27 mẫu tập Test). "
        "Ngưỡng max_length=128 bao phủ 99.65% dữ liệu, giúp tối ưu mạnh tốc độ Transformer.",
    )


def build_slide_04_preprocessing(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_content_chrome(
        slide,
        4,
        "03 · TIỀN XỬ LÝ THUẦN NLP",
        "Đường ống Tiền xử lý 7 Bước Chuyên sâu cho Tiếng Việt",
    )

    # Row 1: Steps 1..4 (y=1.14..2.42)
    steps_row1 = [
        ("1", "Unicode NFC", "Chuẩn hóa NFC, loại URL & ký tự khoảng trắng ẩn (ZWSP, NBSP)."),
        ("2", "Dấu thanh Mới", "hoà → hòa, thuỷ → thủy; bảo vệ âm đầu qu-/gi- (quỷ, gì) & âm đóng."),
        ("3", "Ánh xạ Emoji", "👍 → emoji_pos, 😡 → emoji_neg, emoticon biên an toàn (540 mẫu)."),
        ("4", "Thu gọn Kéo dài", "đẹpppp → đẹp, quáaaaa → quá (Telex/VNI); bảo vệ cứu, lưu, 5000."),
    ]
    sw = 2.86
    sgap = 0.31
    for i, (num, title, desc) in enumerate(steps_row1):
        x = 0.48 + i * (sw + sgap)
        add_card(slide, x, 1.14, sw, 1.28, accent_color=C_INDIGO)
        add_oval(slide, x + 0.14, 1.28, 0.34, C_INDIGO, num, font_size=11.0)
        add_textbox(slide, x + 0.56, 1.28, sw - 0.68, 0.34, title, size=12.5, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))
        add_textbox(slide, x + 0.14, 1.66, sw - 0.28, 0.72, desc, size=11.0, color=C_BODY, line_spacing=1.14, margin=(0, 0, 0, 0))
        if i < 3:
            add_textbox(slide, x + sw + 0.03, 1.56, 0.25, 0.40, "➜", size=16.0, bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))

    # Row 2: Steps 5..7 + Dual Output Switch (y=2.62..3.90)
    steps_row2 = [
        ("5", "Teencode Miền ĐT", "247 từ đơn + 93 cụm từ (ko, đc, tgdd, nv); bảo vệ 500k, 4k, 5000mAh."),
        ("6", "Bảo toàn Chữ hoa", "Mặc định lowercase=False giữ tên hãng (Samsung, iPhone) & tín hiệu PhoBERT."),
        ("7", "Tách từ pyvi", "ViTokenizer nối từ ghép: màn_hình, điện_thoại, nhân_viên khớp fastBPE."),
    ]
    for i, (num, title, desc) in enumerate(steps_row2):
        x = 0.48 + i * (sw + sgap)
        add_card(slide, x, 2.62, sw, 1.28, accent_color=C_TEAL)
        add_oval(slide, x + 0.14, 2.76, 0.34, C_TEAL, num, font_size=11.0)
        add_textbox(slide, x + 0.56, 2.76, sw - 0.68, 0.34, title, size=12.5, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))
        add_textbox(slide, x + 0.14, 3.14, sw - 0.28, 0.72, desc, size=11.0, color=C_BODY, line_spacing=1.14, margin=(0, 0, 0, 0))
        add_textbox(slide, x + sw + 0.03, 3.04, 0.25, 0.40, "➜", size=16.0, bold=True, color=C_INDIGO, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))

    # Output routing card (4th slot on Row 2)
    x4 = 0.48 + 3 * (sw + sgap)
    add_card(slide, x4, 2.62, sw, 1.28, fill_color=C_INDIGO_LIGHT, border_color=C_INDIGO_BORDER, accent_color=C_INDIGO)
    add_textbox(slide, x4 + 0.14, 2.72, sw - 0.28, 0.28, "Chiến lược Đầu vào Theo Tầng", size=11.0, bold=True, color=C_INDIGO, margin=(0, 0, 0, 0))
    add_rich_paragraphs(
        slide,
        x4 + 0.14,
        3.02,
        sw - 0.28,
        0.84,
        items=[
            [("Tầng 1 (SVM): ", True, C_NAVY), ("text_norm (tối ưu TF-IDF).", False, C_BODY)],
            [("Tầng 2 & 3: ", True, C_TEAL_DARK), ("text_segmented (khớp fastBPE).", False, C_BODY)],
        ],
        size=10.2,
        bullet_prefix="• ",
        bullet_color=C_INDIGO,
        line_spacing=1.16,
        space_after=4.0,
        margin=(0, 0, 0, 0),
    )

    # Bottom Left: Real Transformation Trace Example
    add_card(
        slide,
        0.48,
        4.12,
        7.82,
        2.78,
        title="Ví dụ Biến đổi Thực tế (VietnamesePreprocessor.trace())",
        accent_color=C_INDIGO,
    )
    trace_rows = [
        ("Văn bản gốc\n(Raw Review)", "“Đt pin trâu quáaaaa, màn hình đẹp nhưng cam chụp đêm ko đc nét lắm 😡, nv tgdd nhiệt tình 👍”", C_NEG_BG, C_NEG_FG),
        ("Sau Bước 1–6\n(text_norm)", "“điện thoại pin trâu quá, màn hình đẹp nhưng camera chụp đêm không được nét lắm emoji_neg, nhân viên thế giới di động nhiệt tình emoji_pos”", C_NEU_BG, C_NEU_FG),
        ("Sau Bước 7\n(text_segmented)", "“điện_thoại pin trâu quá , màn_hình đẹp nhưng camera chụp đêm không được nét lắm emoji_neg , nhân_viên thế_giới_di_động nhiệt_tình emoji_pos”", C_POS_BG, C_POS_FG),
    ]
    ty = 4.60
    for badge, sample, bg, fg in trace_rows:
        add_pill(slide, 0.64, ty + 0.04, 1.56, 0.56, badge, fg, bg, size=9.5, bold=True)
        add_rect(slide, 2.30, ty, 5.84, 0.66, fill_color=C_CANVAS, border_color=C_DIVIDER, rounded=True, radius=0.08)
        add_textbox(slide, 2.40, ty + 0.03, 5.64, 0.60, sample, size=10.5, italic=(badge.startswith("Văn")), color=C_BODY, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.12, margin=(0, 0, 0, 0))
        ty += 0.74

    # Bottom Right: Engineering Highlights & Guardrails
    add_card(
        slide,
        8.48,
        4.12,
        4.37,
        2.78,
        title="Thiết kế An toàn & Khả năng Tái lập",
        accent_color=C_TEAL,
    )
    add_rich_paragraphs(
        slide,
        8.62,
        4.60,
        4.10,
        2.20,
        items=[
            [("Cờ bật/tắt độc lập: ", True, C_NAVY), ("Từng bước điều khiển qua PreprocessConfig phục vụ Ablation Study.", False, C_BODY)],
            [("Chống hỏng từ hợp lệ: ", True, C_NAVY), ("Không làm biến dạng cứu, lưu, hòa, sữa hay thông số 500k, 4k, 5000mAh.", False, C_BODY)],
            [("Kiểm thử hồi quy 16/16 PASS: ", True, C_TEAL_DARK), ("Xác thực đầy đủ trong tests/test_preprocess.py.", False, C_BODY)],
        ],
        size=12.0,
        line_spacing=1.18,
        space_after=7.0,
    )

    set_speaker_notes(
        slide,
        "Đường ống tiền xử lý thuần NLP gồm 7 bước độc lập có cờ bật/tắt. Điểm kỹ thuật sâu là bảo vệ âm đầu qu-/gi- khi chuẩn hóa dấu thanh, "
        "thu gọn kéo dài chuẩn Telex/VNI (quáaaaa -> quá) mà giữ nguyên cứu/lưu/5000, và từ điển 247 từ đơn + 93 cụm teencode miền smartphone có ranh giới token an toàn. "
        "Quan trọng: Tầng 1 dùng text_norm còn Tầng 2 & 3 dùng text_segmented đã tách từ pyvi khớp fastBPE PhoBERT.",
    )


def build_slide_05_architecture(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_content_chrome(
        slide,
        5,
        "04 · KIẾN TRÚC TỔNG QUAN",
        "Kiến trúc 3 Tầng Thuần NLP (No LLM API) & Mở rộng Nghiên cứu",
    )

    tiers = [
        (
            "TẦNG 1 · HỌC MÁY CỔ ĐIỂN",
            C_SLATE_BADGE,
            "classical_svm (2-Stage) · logreg · svm_direct4",
            [
                [("Đặc trưng: ", True, C_NAVY), ("48,542 chiều (Word 1–2 + Char 3–5 + 36 ngôn ngữ học).", False, C_BODY)],
                [("Cơ chế: ", True, C_NAVY), ("Phân tách 2 giai đoạn AD → Polarity + tinh chỉnh ngưỡng Dev.", False, C_BODY)],
                [("Ưu điểm: ", True, C_NAVY), ("Cực nhanh (3.13 ms CPU), giải thích n-gram tuyến tính.", False, C_BODY)],
                [("Giới hạn: ", True, C_NEG_FG), ("Túi từ mất trật tự → yếu trên mệnh đề tương phản.", False, C_BODY)],
            ],
            "75.22% Joint F1  ·  32.82% Exact",
            C_CANVAS,
            C_SLATE_BADGE,
        ),
        (
            "TẦNG 2 · MẠNG CHUỖI SÂU",
            C_INDIGO,
            "bilstm_attention · bilstm_maxpool",
            [
                [("Biểu diễn: ", True, C_NAVY), ("FastText 200d nội miền (cov=100%) + Char-CNN 96d.", False, C_BODY)],
                [("Cơ chế: ", True, C_NAVY), ("BiLSTM 2 tầng + MHSA 4 đầu + 10-Query Bahdanau Attention.", False, C_BODY)],
                [("Ưu điểm: ", True, C_NAVY), ("Nhỏ gọn (3.99M params, 9.37 ms), tách mệnh đề trái chiều + XAI.", False, C_BODY)],
                [("Đột phá: ", True, C_INDIGO), ("Vượt PhoBERT Vanilla 135M (+1.83% Joint Micro, p < 0.001).", False, C_BODY)],
            ],
            "81.91% Joint F1 (+6.69%)  ·  44.92% Exact",
            C_INDIGO_LIGHT,
            C_INDIGO,
        ),
        (
            "TẦNG 3 · VIETNAMESE TRANSFORMER",
            C_TEAL,
            "phobert_multitask ★ · phobert_vanilla",
            [
                [("Backbone: ", True, C_NAVY), ("vinai/phobert-base-v2 + Last-4-Layer Weighted Pooling.", False, C_BODY)],
                [("Cơ chế: ", True, C_NAVY), ("10-Query Aspect Attention + 3 Heads Đa nhiệm (5× MSD).", False, C_BODY)],
                [("Tối ưu GPU: ", True, C_NAVY), ("Bucketing + BF16 + Fused AdamW → tăng tốc 4.04× (MX570 2GB).", False, C_BODY)],
                [("Vượt trội: ", True, C_TEAL_DARK), ("#1 trên 10/10 khía cạnh; giảm −80.9% lỗi đảo cực tính.", False, C_BODY)],
            ],
            "84.64% Joint F1 (+9.42%)  ·  50.67% Exact",
            C_TEAL_LIGHT,
            C_TEAL_DARK,
        ),
    ]

    tw = 3.88
    tgap = 0.365
    for i, (header, hcol, models_str, bullets, footer_stat, fbg, ffg) in enumerate(tiers):
        x = 0.48 + i * (tw + tgap)
        add_card(slide, x, 1.14, tw, 4.46, fill_color=C_WHITE, border_color=C_BORDER)
        # Colored header banner
        add_rect(slide, x, 1.14, tw, 0.50, fill_color=hcol, rounded=True, radius=0.05)
        add_rect(slide, x, 1.44, tw, 0.20, fill_color=hcol)
        add_textbox(slide, x + 0.14, 1.18, tw - 0.28, 0.42, header, size=12.0, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))

        # Model subtitle pill
        add_pill(slide, x + 0.14, 1.74, tw - 0.28, 0.34, models_str, fg=hcol, bg=fbg, size=9.8, bold=True)

        # Bullets
        add_rich_paragraphs(
            slide,
            x + 0.14,
            2.16,
            tw - 0.28,
            2.80,
            items=bullets,
            size=12.0,
            bullet_color=hcol,
            line_spacing=1.16,
            space_after=6.5,
            margin=(0.02, 0.02, 0.0, 0.0),
        )

        # Bottom metric bar
        add_pill(slide, x + 0.14, 5.06, tw - 0.28, 0.40, footer_stat, fg=ffg, bg=fbg, bd=hcol, size=10.5, bold=True)

        if i < 2:
            add_textbox(slide, x + tw + 0.04, 3.08, 0.29, 0.45, "➜", size=20.0, bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))

    # Bottom Extensibility Card: ViT5 Seq2Seq + VLSP-2018 Adapter
    add_card(
        slide,
        0.48,
        5.78,
        12.37,
        1.14,
        fill_color=C_INDIGO_LIGHT,
        border_color=C_INDIGO_BORDER,
    )
    add_rect(slide, 0.48, 5.78, 0.10, 1.14, fill_color=C_INDIGO)
    add_textbox(slide, 0.72, 5.84, 11.95, 0.28, "MỞ RỘNG KIẾN TRÚC SẴN SÀNG NGHIÊN CỨU (MODULAR EXTENSIBILITY)", size=10.5, bold=True, color=C_INDIGO, margin=(0, 0, 0, 0))
    add_rich_paragraphs(
        slide,
        0.72,
        6.14,
        5.78,
        0.72,
        items=[[("ViT5Seq2SeqABSA (VietAI/vit5-base): ", True, C_NAVY), ("Sinh chuỗi “absa: <text> → BATTERY#Positive ; ...”; serializer/parser pass 50/50 test round-trip, sẵn sàng chạy GPU ≥ 8 GB.", False, C_BODY)]],
        size=11.0,
        bullet_prefix="◆ ",
        bullet_color=C_TEAL,
        line_spacing=1.15,
        margin=(0, 0, 0, 0),
    )
    add_rect(slide, 6.62, 6.18, 0.015, 0.60, fill_color=C_INDIGO_BORDER)
    add_rich_paragraphs(
        slide,
        6.78,
        6.14,
        5.90,
        0.72,
        items=[[("VLSP-2018 Cross-Domain Adapter: ", True, C_NAVY), ("src/data/vlsp_adapter.py ánh xạ chuẩn {ENTITY#ATTRIBUTE, polarity} (Nhà hàng / Khách sạn) sang schema JSONL thống nhất.", False, C_BODY)]],
        size=11.0,
        bullet_prefix="◆ ",
        bullet_color=C_INDIGO,
        line_spacing=1.15,
        margin=(0, 0, 0, 0),
    )

    set_speaker_notes(
        slide,
        "Đây là bức tranh tiến hóa 3 tầng hoàn toàn thuần NLP gồm 7 mô hình có đối chứng chặt chẽ: "
        "Tầng 1 đạt 75.22% Joint F1 ở tốc độ 3.13 ms; Tầng 2 nhảy +6.69% lên 81.91% nhờ FastText nội miền + Char-CNN + 10-Query Attention; "
        "và Tầng 3 PhoBERT Multi-Task đạt đỉnh 84.64% với hơn 50% bình luận đúng trọn vẹn cả 10 khía cạnh. "
        "Ngoài ra hệ thống tích hợp sẵn mô-đun sinh chuỗi ViT5Seq2SeqABSA và bộ chuyển đổi liên miền VLSP-2018.",
    )


def build_slide_06_tier1(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_content_chrome(
        slide,
        6,
        "05 · TẦNG 1 — HỌC MÁY CỔ ĐIỂN",
        "Tầng 1: FeatureUnion 48,542 Đặc trưng, 2-Stage SVM & Ablation",
    )

    # Left Top Card: 48,542 Features
    add_card(
        slide,
        0.48,
        1.14,
        5.25,
        2.74,
        title="Không gian 48,542 Đặc trưng Thuần NLP",
        accent_color=C_INDIGO,
    )
    add_rich_paragraphs(
        slide,
        0.64,
        1.64,
        4.94,
        2.12,
        items=[
            [("Word TF-IDF (1, 2): ", True, C_NAVY), ("sublinear_tf=True, nắm bắt cụm khía cạnh–cảm xúc (pin trâu, chụp đêm, không mượt).", False, C_BODY)],
            [("Char-within-word (3, 5): ", True, C_NAVY), ("Bắt lỗi chính tả & biến thể OOV (youtobe, reamel, khồg).", False, C_BODY)],
            [("36 Đặc trưng Ngôn ngữ học: ", True, C_TEAL_DARK), ("15 từ phủ định, 26 cụm phủ định–cảm xúc, 18 liên từ tương phản, mật độ từ khóa 10 khía cạnh, emoji & hedging.", False, C_BODY)],
        ],
        size=12.0,
        line_spacing=1.18,
        space_after=6.0,
    )

    # Left Bottom Card: 2-Stage Pipeline
    add_card(
        slide,
        0.48,
        4.04,
        5.25,
        2.86,
        title="Kiến trúc Phân tách 2 Giai đoạn + Ngưỡng Dev",
        accent_color=C_TEAL,
    )
    add_rich_paragraphs(
        slide,
        0.64,
        4.52,
        4.94,
        2.26,
        items=[
            [("Stage 1 — Aspect Detection: ", True, C_INDIGO), ("Calibrated LinearSVC dự đoán P(z_a=1|X); tinh chỉnh ngưỡng τ_a ∈ [0.10, 0.85] trên Dev (τ_STORAGE = 0.14 cứu Recall).", False, C_BODY)],
            [("Stage 2 — Polarity (3 lớp): ", True, C_INDIGO), ("class_weight='balanced', chỉ học trên mẫu active (y_a > 0).", False, C_BODY)],
            [("Hợp nhất 4 lớp: ", True, C_NAVY), ("P(y_a=c) = P(z_a=1) · P(p_a=c | z_a=1).", False, C_BODY)],
            [("Tốc độ thực tế: ", True, C_TEAL_DARK), ("SVM 3.13 ms/mẫu · LogReg 2.65 ms/mẫu trên CPU thuần.", False, C_BODY)],
        ],
        size=11.8,
        line_spacing=1.16,
        space_after=5.5,
    )

    # Right Card: 5-Step Ablation Table from classical_ablation.json
    add_card(
        slide,
        5.92,
        1.14,
        6.93,
        5.76,
        title="Bảng Khảo sát Cắt bỏ 5 Bước Tiền xử lý & Kiến trúc (Test N = 2,224)",
        accent_color=C_INDIGO,
    )

    ab_steps = m["ablation"]["steps"]
    short_names = [
        "Raw + Word TF-IDF (Direct 4c)",
        "+ Chuẩn hóa Teencode & Slang",
        "+ Tách từ pyvi (màn_hình)",
        "+ Char (3,5) + 36 Đ.trưng NN",
        "+ 2-Stage + Ngưỡng Dev (SVM)",
    ]
    rows = []
    for idx, st in enumerate(ab_steps):
        ts = st["test_summary"]
        rows.append([
            str(st["step"]),
            short_names[idx],
            f"{st['n_features']:,}",
            pct(ts["ad_micro_f1"]),
            pct(ts["polarity_macro_f1"]),
            pct(ts["joint_micro_f1"]),
            pct(ts["joint_macro_f1"]),
        ])

    add_styled_table(
        slide,
        6.08,
        1.64,
        6.61,
        2.94,
        headers=["B", "Cấu hình Thực nghiệm", "Đ.trưng", "AD F1", "Pol F1", "Joint Micro", "Joint Macro"],
        rows=rows,
        col_widths=[0.36, 2.58, 0.72, 0.70, 0.70, 0.80, 0.80],
        font_size=10.3,
        header_size=10.0,
        highlight_rows={
            1: (C_TEAL_LIGHT, C_TEAL_DARK, True),
            4: (C_INDIGO_LIGHT, C_INDIGO, True),
        },
        col_aligns=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
    )

    # Key findings below table
    add_rect(slide, 6.08, 4.74, 6.61, 2.00, fill_color=C_CANVAS, border_color=C_DIVIDER, rounded=True, radius=0.06)
    add_textbox(slide, 6.24, 4.82, 6.30, 0.30, "3 Phát hiện Khoa học từ Bảng Ablation Tầng 1", size=12.0, bold=True, color=C_INDIGO, margin=(0, 0, 0, 0))
    add_rich_paragraphs(
        slide,
        6.22,
        5.14,
        6.34,
        1.54,
        items=[
            [("Teencode là đòn bẩy số 1 (+1.22% Joint Micro): ", True, C_TEAL_DARK), ("Hội tụ ko/k → không, đc/dc → được, giảm nhiễu 31,504 → 29,291 đặc trưng.", False, C_BODY)],
            [("Tách từ pyvi giảm −0.83% trên TF-IDF thưa: ", True, C_NEU_FG), ("Ghép cứng màn_hình cắt chia sẻ với từ viết tắt màn (trái ngược với PhoBERT cần pyvi).", False, C_BODY)],
            [("2-Stage + Dev Thresholds: ", True, C_INDIGO), ("AD Micro nhảy vọt +2.49% (87.93%), Pol Macro +2.86%, cứu STORAGE +15.62% (36.84% → 52.46%).", False, C_BODY)],
        ],
        size=11.3,
        line_spacing=1.15,
        space_after=4.5,
        margin=(0, 0, 0, 0),
    )

    set_speaker_notes(
        slide,
        "Ở Tầng 1, chúng em kết hợp Word TF-IDF (1,2), Char (3,5) và 36 đặc trưng ngôn ngữ học thành 48,542 đặc trưng trên kiến trúc 2 giai đoạn. "
        "Bảng Ablation 5 bước chỉ rõ: chuẩn hóa Teencode giúp tăng mạnh nhất +1.22% Joint Micro-F1 (74.47% lên 75.69%); "
        "bước pyvi giảm nhẹ trên không gian thưa TF-IDF nhưng bắt buộc cho PhoBERT; và kiến trúc 2-Stage kéo AD Micro-F1 đạt 87.93%, cứu STORAGE tăng +15.62%.",
    )


def build_slide_07_tier2(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_content_chrome(
        slide,
        7,
        "06 · TẦNG 2 — MẠNG CHUỖI SÂU",
        "Tầng 2: BiLSTM + Multi-Head & 10-Query Aspect Attention",
    )

    # Left Card: Architecture Diagram
    add_card(
        slide,
        0.48,
        1.14,
        6.50,
        5.76,
        title="Kiến trúc AspectAwareBiLSTMAttention (3.99M Tham số)",
        accent_color=C_INDIGO,
        title_size=12.6,
    )

    # Dual input boxes
    add_rect(slide, 0.72, 1.62, 2.90, 0.76, fill_color=C_INDIGO_LIGHT, border_color=C_INDIGO_BORDER, rounded=True, radius=0.08)
    add_textbox(slide, 0.80, 1.66, 2.74, 0.68, "Word Embedding (200d)\nGensim FastText nội miền\nvocab = 4,353 · cov = 100%", size=10.5, bold=True, color=C_INDIGO, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.12)

    add_rect(slide, 3.84, 1.62, 2.90, 0.76, fill_color=C_INDIGO_LIGHT, border_color=C_INDIGO_BORDER, rounded=True, radius=0.08)
    add_textbox(slide, 3.92, 1.66, 2.74, 0.68, "Multi-Scale Char-CNN (96d)\nchar_emb = 32d · kernels (2,3,4)\n32 filters/kernel (chống OOV)", size=10.5, bold=True, color=C_INDIGO, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.12)

    # Down arrows
    add_textbox(slide, 3.53, 2.38, 0.40, 0.24, "▼", size=11.0, bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))

    stack_boxes = [
        ("Concat (296d) + SpatialDropout1D  ➜  2-Layer BiLSTM (hidden = 192 → 384d)", C_WHITE, C_BORDER, C_NAVY),
        ("Multi-Head Self-Attention (4 heads) + Residual + LayerNorm + FFN", C_WHITE, C_BORDER, C_NAVY),
        ("★  10-Query Aspect-Specific Bahdanau Attention (q₁..q₁₀)\nα: [B, 10, T] (∑_t α_{a,t} = 1.0)  ➜  10 Context Vectors c_a: [B, 10, 384]", C_TEAL_LIGHT, C_TEAL, C_TEAL_DARK),
        ("Vectorized Multi-Task Heads (MSD): Joint 4c + AD Binary + Polarity 3c\n+ Dev Threshold Tuning (β = 0.50)  ➜  Calibrated Probs [B, 10, 4]", C_INDIGO_LIGHT, C_INDIGO, C_INDIGO),
    ]
    by = 2.66
    for idx, (txt, bg, bd, fg) in enumerate(stack_boxes):
        bh = 0.80 if "\n" in txt else 0.58
        add_rect(slide, 0.72, by, 6.02, bh, fill_color=bg, border_color=bd, border_pt=1.2 if idx == 2 else 0.9, rounded=True, radius=0.08)
        add_textbox(slide, 0.84, by + 0.04, 5.78, bh - 0.08, txt, size=11.0, bold=(idx >= 2), color=fg, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.16)
        if idx < len(stack_boxes) - 1:
            add_textbox(slide, 3.53, by + bh + 0.02, 0.40, 0.24, "▼", size=11.0, bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))
        by += bh + 0.28

    # Right Top Card: Math & Efficiency
    add_card(
        slide,
        7.18,
        1.14,
        5.67,
        2.68,
        title="Cơ chế 10-Query Bahdanau Attention & Độ gọn nhẹ",
        accent_color=C_TEAL,
    )
    add_rect(slide, 7.36, 1.62, 5.31, 0.74, fill_color=C_NAVY, rounded=True, radius=0.08)
    add_textbox(
        slide,
        7.44,
        1.65,
        5.15,
        0.68,
        text="e_{a,t} = v_aᵀ tanh(W_h h_t + W_q q_a + b)\nα_{a,t} = MaskedSoftmax_t(e_{a,t}),   c_a = ∑_t α_{a,t} h_t",
        size=11.5,
        bold=True,
        color=C_DARK_TEXT,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        line_spacing=1.25,
    )
    add_rich_paragraphs(
        slide,
        7.34,
        2.46,
        5.35,
        1.28,
        items=[
            [("Tách biệt ngữ cảnh tuyệt đối: ", True, C_NAVY), ("Mỗi khía cạnh có phân phối chú ý α_a độc lập (sai số tổng = 0.0) → không trộn khen/chê.", False, C_BODY)],
            [("Tối ưu Edge Deployment: ", True, C_TEAL_DARK), ("Chỉ 3.99M tham số (~16 MB), độ trễ 9.37 ms/mẫu — đạt 96.8% F1 của PhoBERT với kích thước nhỏ hơn 34×!", False, C_BODY)],
        ],
        size=11.8,
        line_spacing=1.16,
        space_after=5.0,
    )

    # Right Bottom Card: Controlled Ablation (Attention vs MaxPool)
    add_card(
        slide,
        7.18,
        3.98,
        5.67,
        2.92,
        title="Đối chứng Có kiểm soát: Aspect-Attention vs MaxPool",
        accent_color=C_INDIGO,
    )
    att = m["summary"]["models"]["bilstm_attention"]
    mxp = m["summary"]["models"]["bilstm_maxpool"]
    ab_rows = [
        ("Joint Micro-F1", pct(mxp["summary"]["joint_micro_f1"]), pct(att["summary"]["joint_micro_f1"]), "+0.22%"),
        ("Joint Macro-F1 ★", pct(mxp["summary"]["joint_macro_f1"]), pct(att["summary"]["joint_macro_f1"]), "+1.63%"),
        ("Polarity Accuracy", pct(mxp["summary"]["polarity_accuracy"]), pct(att["summary"]["polarity_accuracy"]), "+1.12%"),
        ("4-Class Macro-F1", pct(mxp["summary"]["macro_4class_f1"]), pct(att["summary"]["macro_4class_f1"]), "+0.82%"),
        ("STORAGE Joint F1 ★", pct(mxp["per_aspect_joint"]["STORAGE"]["f1"]), pct(att["per_aspect_joint"]["STORAGE"]["f1"]), "+16.21%"),
    ]
    add_styled_table(
        slide,
        7.34,
        4.48,
        5.35,
        1.88,
        headers=["Độ đo (Test N=2,224)", "MaxPool", "Aspect-Attn", "Δ (Attn−Max)"],
        rows=ab_rows,
        col_widths=[2.05, 1.05, 1.15, 1.10],
        font_size=10.5,
        header_size=10.2,
        highlight_rows={
            1: (C_TEAL_LIGHT, C_TEAL_DARK, True),
            4: (C_INDIGO_LIGHT, C_INDIGO, True),
        },
    )
    add_textbox(
        slide,
        7.34,
        6.44,
        5.35,
        0.38,
        text="★ Cùng backbone FastText+Char-CNN+BiLSTM: Attention cứu STORAGE (+16.21%) & mở khóa XAI!",
        size=10.8,
        bold=True,
        color=C_TEAL_DARK,
        valign=MSO_ANCHOR.MIDDLE,
    )

    set_speaker_notes(
        slide,
        "Tầng 2 kết hợp FastText 200d nội miền (phủ 100% vocab) với Char-CNN đa tỷ lệ, BiLSTM 2 tầng, Multi-Head Self-Attention "
        "và điểm nhấn cốt lõi là 10-Query Aspect-Specific Bahdanau Attention. "
        "Đối chứng có kiểm soát với BiLSTM-MaxPool trên cùng backbone cho thấy Attention nâng Joint Macro-F1 +1.63% (77.36% -> 78.99%), "
        "cứu khía cạnh hiếm STORAGE nhảy vọt +16.21% (44.90% -> 61.11%), chỉ nặng 3.99M tham số (16 MB) và chạy 9.37 ms/mẫu.",
    )


def build_slide_08_tier3(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_content_chrome(
        slide,
        8,
        "07 · TẦNG 3 — VIETNAMESE TRANSFORMER",
        "Tầng 3: PhoBERT-v2 Multi-Task & Tối ưu GPU Phổ thông (MX570 2 GB)",
    )

    # Left Card: Architecture + Multi-Task Loss
    add_card(
        slide,
        0.48,
        1.14,
        6.25,
        5.76,
        title="Kiến trúc PhoBERT-v2 Multi-Task (137.44M Params)",
        accent_color=C_INDIGO,
    )
    t3_boxes = [
        ("Backbone: vinai/phobert-base-v2 (12 Layers · fastBPE max_len = 128)\nBottom-6 + Emb Frozen (FP16)  |  Top-6 Unfrozen (BF16 · 44.96M)", C_INDIGO_LIGHT, C_INDIGO_BORDER, C_INDIGO),
        ("Last-4-Layer Learnable Weighted Pooling:  H_w = ∑_{l=9..12} w_l · H^(l)", C_WHITE, C_BORDER, C_NAVY),
        ("★  10-Query Aspect-Specific Attention Pooling  ➜  Concat [c_a ; h_CLS ; h_mean]", C_TEAL_LIGHT, C_TEAL, C_TEAL_DARK),
        ("3 Đầu ra Đa nhiệm (5× Multi-Sample Dropout):\nHead 1: AD Binary (10)  ·  Head 2: Polarity (10×3)  ·  Head 3: Joint 4c (10×4)", C_WHITE, C_BORDER, C_NAVY),
        ("Probability Fusion (α_fuse = 0.70 trên Dev) + Per-Aspect Dev Thresholds", C_INDIGO_LIGHT, C_INDIGO, C_INDIGO),
    ]
    y = 1.62
    for idx, (txt, bg, bd, fg) in enumerate(t3_boxes):
        bh = 0.72 if "\n" in txt else 0.50
        add_rect(slide, 0.70, y, 5.81, bh, fill_color=bg, border_color=bd, border_pt=1.2 if idx == 2 else 0.9, rounded=True, radius=0.08)
        add_textbox(slide, 0.80, y + 0.03, 5.61, bh - 0.06, txt, size=10.8, bold=(idx in (0, 2, 4)), color=fg, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.16)
        if idx < len(t3_boxes) - 1:
            add_textbox(slide, 3.40, y + bh + 0.01, 0.40, 0.22, "▼", size=10.5, bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))
        y += bh + 0.24

    # Loss pill at bottom of Left Card
    add_rect(slide, 0.70, 5.86, 5.81, 0.86, fill_color=C_NAVY, rounded=True, radius=0.08)
    add_textbox(
        slide,
        0.80,
        5.90,
        5.61,
        0.78,
        text="L = L_joint + 0.5 · L_AD + 0.5 · L_pol\nClass-Balanced Focal Loss (γ = 1.0, label_smoothing = 0.02)",
        size=11.5,
        bold=True,
        color=C_DARK_TEXT,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        line_spacing=1.24,
    )

    # Right Top Card: MX570 2GB GPU Speedup
    add_card(
        slide,
        6.92,
        1.14,
        5.93,
        2.74,
        title="Kỹ thuật Tối ưu GPU Phổ thông (NVIDIA MX570 2 GB)",
        accent_color=C_TEAL,
    )
    # Speedup badge left + bullets right
    add_rect(slide, 7.10, 1.66, 1.78, 2.02, fill_color=C_TEAL, rounded=True, radius=0.08)
    add_textbox(slide, 7.14, 1.82, 1.70, 0.62, "4.04×", size=30.0, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))
    add_textbox(slide, 7.16, 2.46, 1.66, 1.12, "Tăng tốc huấn luyện\n46.0 → 11.4 phút/ep\n\nVRAM đỉnh chỉ\n1,327.5 MB", size=10.2, bold=True, color=C_TEAL_LIGHT, align=PP_ALIGN.CENTER, line_spacing=1.18, margin=(0, 0, 0, 0))

    add_rich_paragraphs(
        slide,
        8.98,
        1.64,
        3.74,
        2.10,
        items=[
            [("Length Bucketing: ", True, C_NAVY), ("max_tokens=1280 giảm đệm TB ~95 → 40.7 token.", False, C_BODY)],
            [("BF16 AMP + Fused AdamW: ", True, C_NAVY), ("Khai thác gốc nhân Ampere sm_86.", False, C_BODY)],
            [("Hội tụ ổn định: ", True, C_TEAL_DARK), ("6 epochs (68.5 phút), best epoch = 6, eff_batch = 32.", False, C_BODY)],
        ],
        size=11.5,
        line_spacing=1.16,
        space_after=6.0,
    )

    # Right Bottom Card: Controlled Ablation vs PhoBERT Vanilla
    add_card(
        slide,
        6.92,
        4.04,
        5.93,
        2.86,
        title="Đối chứng: phobert_multitask vs phobert_vanilla",
        accent_color=C_INDIGO,
        title_size=12.6,
    )
    mt = m["summary"]["models"]["phobert_multitask"]
    vn = m["summary"]["models"]["phobert_vanilla"]
    v_rows = [
        ("Joint Micro-F1 ★", pct(vn["summary"]["joint_micro_f1"]), pct(mt["summary"]["joint_micro_f1"]), "+4.56%"),
        ("Joint Macro-F1 ★", pct(vn["summary"]["joint_macro_f1"]), pct(mt["summary"]["joint_macro_f1"]), "+10.69%"),
        ("Polarity Macro (Gold)", pct(vn["summary"]["polarity_macro_f1"]), pct(mt["summary"]["polarity_macro_f1"]), "+8.61%"),
        ("Exact-Match Review", pct(vn["summary"]["exact_match_review_ratio"]), pct(mt["summary"]["exact_match_review_ratio"]), "+7.23%"),
        ("STORAGE Joint F1 ★", pct(vn["per_aspect_joint"]["STORAGE"]["f1"]), pct(mt["per_aspect_joint"]["STORAGE"]["f1"]), "+63.33%"),
    ]
    add_styled_table(
        slide,
        7.08,
        4.52,
        5.61,
        1.86,
        headers=["Độ đo (Cùng Backbone)", "Vanilla (CLS)", "Multi-Task", "Δ Cải thiện"],
        rows=v_rows,
        col_widths=[2.12, 1.12, 1.18, 1.19],
        font_size=10.5,
        header_size=10.2,
        highlight_rows={
            0: (C_INDIGO_LIGHT, C_INDIGO, True),
            4: (C_POS_BG, C_POS_FG, True),
        },
    )
    add_textbox(
        slide,
        7.08,
        6.45,
        5.61,
        0.38,
        text="★ Giải cứu hoàn toàn khía cạnh đuôi dài STORAGE (0.00% → 63.33%) · McNemar p = 1.98e-33!",
        size=10.8,
        bold=True,
        color=C_POS_FG,
        valign=MSO_ANCHOR.MIDDLE,
    )

    set_speaker_notes(
        slide,
        "Tầng 3 nâng cấp vinai/phobert-base-v2 bằng Last-4-Layer Weighted Pooling, 10-Query Aspect Attention và 3 đầu ra đa nhiệm dùng Class-Balanced Focal Loss. "
        "Về kỹ thuật hệ thống, trên GPU phổ thông NVIDIA MX570 chỉ 2 GB VRAM, nhờ Length Bucketing + BF16 + Fused AdamW + đóng băng 6 tầng dưới, "
        "tốc độ huấn luyện tăng 4.04× (46.0 xuống 11.4 phút/epoch) với VRAM đỉnh chỉ 1,327.5 MB. "
        "So với phobert_vanilla trên cùng backbone, thiết kế đa nhiệm vượt +4.56% Joint Micro, +10.69% Joint Macro và cứu STORAGE từ 0.00% lên 63.33%.",
    )


def build_slide_09_results(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_content_chrome(
        slide,
        9,
        "08 · KẾT QUẢ THỰC NGHIỆM",
        "Tổng hợp Hiệu năng 7 Mô hình (Test N = 2,224) & Kiểm định McNemar",
    )

    # Top Full-Width Leaderboard Card
    add_card(slide, 0.48, 1.10, 12.37, 2.62, fill_color=C_WHITE, border_color=C_BORDER)
    ordered_keys = [
        ("classical_logreg", "T1 · LogReg (2-Stage)", "Tầng 1"),
        ("classical_svm_direct4", "T1 · SVM (Direct 4c)", "Tầng 1"),
        ("classical_svm", "T1 · SVM (2-Stage)", "Tầng 1"),
        ("bilstm_maxpool", "T2 · BiLSTM-MaxPool", "Tầng 2"),
        ("bilstm_attention", "T2 · BiLSTM + Aspect-Attn", "Tầng 2"),
        ("phobert_vanilla", "T3 · PhoBERT (CLS Vanilla)", "Tầng 3"),
        ("phobert_multitask", "T3 · PhoBERT Multi-Task ★", "Tầng 3"),
    ]
    lb_rows = []
    for k, disp, tier_s in ordered_keys:
        md = m["summary"]["models"][k]
        s = md["summary"]
        lb_rows.append([
            disp,
            tier_s,
            pct(s["ad_micro_f1"]),
            pct(s["polarity_macro_f1"]),
            pct(s["polarity_e2e_macro_f1"]),
            pct(s["joint_micro_f1"]),
            pct(s["joint_macro_f1"]),
            pct(s["exact_match_review_ratio"]),
            f"{md['inference_time_ms_per_sample']:.2f} ms",
        ])

    add_styled_table(
        slide,
        0.60,
        1.20,
        12.13,
        2.42,
        headers=[
            "Mô hình",
            "Tầng",
            "AD Micro",
            "Pol (Gold)",
            "Pol (E2E)",
            "Joint Micro ★",
            "Joint Macro",
            "Exact Review",
            "Latency",
        ],
        rows=lb_rows,
        col_widths=[2.62, 0.86, 1.05, 1.08, 1.05, 1.32, 1.18, 1.18, 1.05],
        font_size=10.3,
        header_size=10.2,
        highlight_rows={
            4: (C_INDIGO_LIGHT, C_INDIGO, True),
            6: (C_TEAL_LIGHT, C_TEAL_DARK, True),
        },
    )

    # Bottom Left: Real model_comparison_bar.png
    add_card(slide, 0.48, 3.84, 7.98, 3.08, fill_color=C_WHITE, border_color=C_BORDER)
    add_picture_fit(
        slide,
        FIGURES_DIR / "model_comparison_bar.png",
        0.56,
        3.90,
        7.82,
        2.96,
        pad=0.03,
    )

    # Bottom Right: McNemar Significance Card
    add_card(
        slide,
        8.62,
        3.84,
        4.23,
        3.08,
        title="Kiểm định McNemar (α = 0.01)",
        accent_color=C_TEAL,
    )
    mc_rows = [
        ("T3 vs T1 (SVM)", "464.55", "4.9e-103"),
        ("T2 vs T1 (SVM)", "248.73", "4.9e-56"),
        ("T3 vs Vanilla", "145.17", "2.0e-33"),
        ("T3 vs T2 (BiLSTM)", "55.64", "8.7e-14"),
        ("BiLSTM vs Vanilla", "13.50", "2.4e-4"),
    ]
    add_styled_table(
        slide,
        8.76,
        4.32,
        3.95,
        1.78,
        headers=["Cặp đối sánh", "χ² (cell)", "p-value"],
        rows=mc_rows,
        col_widths=[1.82, 0.96, 1.17],
        font_size=10.0,
        header_size=10.0,
        highlight_rows={
            0: (C_TEAL_LIGHT, C_TEAL_DARK, True),
            4: (C_INDIGO_LIGHT, C_INDIGO, True),
        },
        header_fill=C_TEAL_DARK,
    )
    add_textbox(
        slide,
        8.76,
        6.18,
        3.95,
        0.64,
        text="★ BiLSTM+Attn (3.99M) vượt PhoBERT Vanilla (135M) có ý nghĩa thống kê (p < 0.001)!",
        size=10.4,
        bold=True,
        color=C_INDIGO,
        line_spacing=1.18,
    )

    set_speaker_notes(
        slide,
        "Bảng tổng hợp 7 mô hình trên tập Test N=2,224 chứng minh tiến bộ rõ rệt qua từng tầng: "
        "Joint Micro-F1 tăng từ 75.22% (T1 SVM) -> 81.91% (T2 BiLSTM+Attn) -> 84.64% (T3 PhoBERT Multi-Task), Exact-Match Review vượt 50.67%. "
        "Kiểm định McNemar xác nhận mọi bước nhảy đều có p << 0.001. Đặc biệt nhấn mạnh BiLSTM+Attn 3.99M tham số thắng PhoBERT Vanilla 135M (p=2.39e-4).",
    )


def build_slide_10_aspects_cm(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_content_chrome(
        slide,
        10,
        "09 · PHÂN TÍCH KHÍA CẠNH & NHẦM LẪN",
        "Hiệu năng trên 10 Khía cạnh & Ma trận Nhầm lẫn 4 Lớp",
    )

    # Left Card: Per-Aspect Heatmap
    add_card(
        slide,
        0.48,
        1.12,
        6.08,
        5.80,
        title="Bản đồ nhiệt Joint F1 (%) theo 10 Khía cạnh",
        accent_color=C_INDIGO,
    )
    add_picture_fit(
        slide,
        FIGURES_DIR / "per_aspect_f1_heatmap.png",
        0.56,
        1.56,
        5.92,
        3.14,
        pad=0.03,
    )
    add_rect(slide, 0.64, 4.78, 5.76, 2.00, fill_color=C_CANVAS, border_color=C_DIVIDER, rounded=True, radius=0.06)
    add_rich_paragraphs(
        slide,
        0.74,
        4.86,
        5.56,
        1.84,
        items=[
            [("Dẫn đầu tuyệt đối 10/10 khía cạnh: ", True, C_INDIGO), ("phobert_multitask đạt đỉnh CAMERA (89.06%), GENERAL (87.52%), BATTERY (87.05%).", False, C_BODY)],
            [("Bứt phá ngữ cảnh ngầm (T3 − T1): ", True, C_TEAL_DARK), ("DESIGN (+14.74%), SCREEN (+14.04%), CAMERA (+12.44%) tách chuẩn từ 'đẹp/mượt'.", False, C_BODY)],
            [("Giải cứu đuôi dài STORAGE (n=27): ", True, C_POS_FG), ("Vanilla sụp đổ 0.00% → BiLSTM+Attn 61.11% → PhoBERT Multi-Task 63.33%.", False, C_BODY)],
        ],
        size=11.5,
        line_spacing=1.15,
        space_after=5.0,
    )

    # Right Card: Confusion Matrix + Error Decomposition
    add_card(
        slide,
        6.77,
        1.12,
        6.08,
        5.80,
        title="Ma trận Nhầm lẫn 4 Lớp & Phân rã Lỗi qua 3 Tầng",
        accent_color=C_TEAL,
    )
    add_picture_fit(
        slide,
        FIGURES_DIR / "confusion_matrix_best.png",
        6.85,
        1.56,
        5.92,
        2.78,
        pad=0.03,
    )
    # 3 crisp metric delta pills
    add_pill(slide, 6.93, 4.44, 1.82, 0.36, "Tổng lỗi: −37.6%", C_INDIGO, C_INDIGO_LIGHT, C_INDIGO_BORDER, size=10.5)
    add_pill(slide, 8.87, 4.44, 1.94, 0.36, "Đảo Pos↔Neg: −80.9%", C_POS_FG, C_POS_BG, C_POS_BD, size=10.5)
    add_pill(slide, 10.93, 4.44, 1.76, 0.36, "Neutral: +19.85%", C_NEU_FG, C_NEU_BG, C_NEU_BD, size=10.5)

    add_rect(slide, 6.93, 4.90, 5.76, 1.88, fill_color=C_CANVAS, border_color=C_DIVIDER, rounded=True, radius=0.06)
    add_rich_paragraphs(
        slide,
        7.03,
        4.98,
        5.56,
        1.72,
        items=[
            [("Tổng lỗi ô (trên 22,240 ô): ", True, C_NAVY), ("2,561 (SVM) → 1,876 (BiLSTM) → 1,599 (PhoBERT Multi-Task).", False, C_BODY)],
            [("Triệt tiêu đảo ngược cực tính: ", True, C_POS_FG), ("Giảm từ 351 xuống chỉ 67 ô (0.30% tổng ô — 29 Neg→Pos, 38 Pos→Neg).", False, C_BODY)],
            [("Cải thiện nút thắt Neutral: ", True, C_NEU_FG), ("Gold F1 tăng 50.29% (SVM) → 65.44% (BiLSTM) → 70.14% (PhoBERT, E2E 73.25%).", False, C_BODY)],
        ],
        size=11.5,
        line_spacing=1.15,
        space_after=5.0,
    )

    set_speaker_notes(
        slide,
        "Bản đồ nhiệt bên trái cho thấy phobert_multitask đứng số 1 ở toàn bộ 10/10 khía cạnh; cột STORAGE ngoài cùng cho thấy rõ cú sụp đổ 0.0% của Vanilla và khả năng giải cứu lên 63.3% của thiết kế đa nhiệm. "
        "Bên phải, tổng lỗi giảm 37.6% (2,561 -> 1,599), đặc biệt lỗi đảo cực tính Pos<->Neg giảm tới 80.9% (351 -> 67 ô), và F1 lớp Neutral tăng gần +20% (50.3% -> 70.1%).",
    )


def build_slide_11_ablation(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_content_chrome(
        slide,
        11,
        "10 · NGHIÊN CỨU CẮT BỎ",
        "Nghiên cứu Cắt bỏ Toàn diện (Tiền xử lý & Kiến trúc Sâu)",
    )

    # Top Hero Figure Card
    add_card(slide, 0.48, 1.12, 12.37, 4.02, fill_color=C_WHITE, border_color=C_BORDER)
    add_picture_fit(
        slide,
        FIGURES_DIR / "ablation_study.png",
        0.58,
        1.18,
        12.17,
        3.90,
        pad=0.04,
    )

    # Bottom 4 Academic Finding Cards
    findings = [
        (
            "01 · Teencode là Đòn bẩy #1",
            C_TEAL,
            "Chuẩn hóa 247+93 teencode tăng +1.22% Joint Micro-F1 (74.47% → 75.69%) và giảm nhiễu từ vựng −7% cho Tầng 1.",
        ),
        (
            "02 · Tách từ pyvi Theo Tầng",
            C_NEU_FG,
            "TF-IDF thưa giảm nhẹ (−0.83%) khi ghép cứng màn_hình, nhưng PhoBERT-v2 bắt buộc dùng pyvi để khớp fastBPE.",
        ),
        (
            "03 · Cứu Đuôi dài & Recall",
            C_INDIGO,
            "2-Stage + Dev Threshold kéo AD +2.49% (STORAGE +15.62%); BiLSTM+Attn vượt MaxPool +16.21% ở STORAGE.",
        ),
        (
            "04 · Kiến trúc ≥ Backbone",
            C_POS_FG,
            "BiLSTM+Attn (3.99M) thắng PhoBERT CLS (135M); Multi-Task + 10-Query cộng hưởng đẩy PhoBERT +10.69% Macro-F1.",
        ),
    ]
    fw = 2.96
    fgap = 0.176
    for i, (ftitle, facc, fbody) in enumerate(findings):
        x = 0.48 + i * (fw + fgap)
        add_card(slide, x, 5.28, fw, 1.64, title=ftitle, accent_color=facc, title_color=facc, title_size=12.0)
        add_textbox(
            slide,
            x + 0.14,
            5.74,
            fw - 0.28,
            1.10,
            text=fbody,
            size=11.3,
            color=C_BODY,
            line_spacing=1.18,
            margin=(0.0, 0.0, 0.0, 0.0),
        )

    set_speaker_notes(
        slide,
        "Slide 11 đúc kết 4 quy luật học thuật từ nghiên cứu cắt bỏ cả tiền xử lý (Panel A) lẫn kiến trúc sâu (Panel B): "
        "(1) Teencode là đòn bẩy số 1 ở Tầng 1; (2) Chọn tách từ pyvi theo từng tầng thay vì áp cứng; "
        "(3) Phân tách 2-Stage + Attention + ngưỡng Dev cứu mạnh khía cạnh đuôi dài; và (4) Kiến trúc trích xuất theo khía cạnh quan trọng ngang ngửa backbone tiền huấn luyện.",
    )


def build_slide_12_errors(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_content_chrome(
        slide,
        12,
        "11 · PHÂN TÍCH LỖI NGÔN NGỮ HỌC",
        "Đánh giá 12 Lát cắt Ngôn ngữ học & Case Study Thực tế Tập Test",
    )

    # Top Left: Real linguistic_error_slices.png
    add_card(slide, 0.48, 1.12, 8.35, 3.60, fill_color=C_WHITE, border_color=C_BORDER)
    add_picture_fit(
        slide,
        FIGURES_DIR / "linguistic_error_slices.png",
        0.56,
        1.18,
        8.19,
        3.48,
        pad=0.03,
    )

    # Top Right: 3 Linguistic Delta KPI cards
    sm = m["errors"]["slice_metrics"]
    c_svm = sm["contrasting_mixed_polarity"]["classical_svm"]["joint_micro_f1"]
    c_t3 = sm["contrasting_mixed_polarity"]["phobert_multitask"]["joint_micro_f1"]
    l_svm = sm["long_reviews"]["classical_svm"]["joint_micro_f1"]
    l_t3 = sm["long_reviews"]["phobert_multitask"]["joint_micro_f1"]

    right_kpis = [
        (f"+{(c_t3 - c_svm)*100:.2f}%", "Tương phản Trái chiều (n=258)", f"SVM {pct(c_svm)} → BiLSTM 81.45% → PhoBERT {pct(c_t3)}", C_TEAL),
        (f"+{(l_t3 - l_svm)*100:.2f}%", "Câu dài > 44 từ (n=536)", f"SVM {pct(l_svm)} → BiLSTM 77.65% → PhoBERT {pct(l_t3)}", C_INDIGO),
        ("−80.9% / −37.6%", "Giảm Đảo cực tính / Tổng lỗi", "Pos↔Neg: 351 → 67 ô · Tổng: 2,561 → 1,599 ô", C_POS_FG),
    ]
    ry = 1.12
    for val, lbl, sub, acc in right_kpis:
        add_kpi_card(slide, 8.98, ry, 3.87, 1.12, val, lbl, accent=acc, sublabel=sub, val_size=20.0)
        ry += 1.24

    # Bottom 2 Real Test Case Study Cards
    add_card(
        slide,
        0.48,
        4.86,
        6.08,
        2.06,
        title="Case Study 1 · Test ID=926 — Thành ngữ Phủ định Kép Tiếng Việt",
        accent_color=C_INDIGO,
        title_size=12.2,
    )
    add_textbox(
        slide,
        0.64,
        5.32,
        5.76,
        0.62,
        text="“Máy xài tốt, đẹp nhưng cho 4 sao vì bắt sóng quá yếu và vân tay k đc nhạy. Nhân viên của tgdd thứ 2 thì k ở đâu thứ nhất”",
        size=11.0,
        italic=True,
        color=C_INDIGO,
        line_spacing=1.15,
    )
    add_rich_paragraphs(
        slide,
        0.64,
        5.98,
        5.76,
        0.84,
        items=[
            [("BiLSTM (T2): ", True, C_NEG_FG), ("Bị chữ 'k' đánh lừa → sai SER&ACC: Negative.", False, C_BODY)],
            [("PhoBERT Multi-Task (T3): ", True, C_POS_FG), ("Đúng 4/4 (100%) — hiểu đúng thành ngữ khen SER&ACC: Positive!", False, C_BODY)],
        ],
        size=11.2,
        bullet_prefix="▸ ",
        bullet_color=C_INDIGO,
        line_spacing=1.15,
        space_after=3.0,
    )

    add_card(
        slide,
        6.77,
        4.86,
        6.08,
        2.06,
        title="Case Study 2 · Test ID=1110 — Liên từ 'song' & Trần lỗi Hedging",
        accent_color=C_TEAL,
        title_size=12.2,
    )
    add_textbox(
        slide,
        6.93,
        5.32,
        5.76,
        0.62,
        text="“...điện thoại khá mượt, pin tốt, kiểu dáng sang trọng... song cho 1 sao vì thái độ nhân viên. Tư vấn kiểu quát vào mặt, không hài lòng.”",
        size=11.0,
        italic=True,
        color=C_TEAL_DARK,
        line_spacing=1.15,
    )
    add_rich_paragraphs(
        slide,
        6.93,
        5.98,
        5.76,
        0.84,
        items=[
            [("SVM & BiLSTM: ", True, C_NEG_FG), ("Bị 4 mệnh đề khen áp đảo → sai SER&ACC: Positive. ", False, C_BODY), ("PhoBERT: Đúng 5/5!", True, C_POS_FG)],
            [("Trần lỗi còn lại: ", True, C_NEU_FG), ("Lối nói rào đón 'cũng ổn / cũng được' (ID=436) và trái chiều nội khía cạnh (ID=383).", False, C_BODY)],
        ],
        size=11.2,
        bullet_prefix="▸ ",
        bullet_color=C_TEAL,
        line_spacing=1.15,
        space_after=3.0,
    )

    set_speaker_notes(
        slide,
        "Phân tích 12 lát cắt ngôn ngữ học cho thấy 'Tương phản trái chiều' là thước đo phân tầng rõ nhất: Tầng 1 tụt còn 68.67% trong khi Tầng 3 đạt 82.23% (+13.56%). "
        "Chỉ vào 2 ví dụ thật tập Test: ID=926 với thành ngữ phủ định kép 'thứ 2 thì k ở đâu thứ nhất' chỉ PhoBERT hiểu đúng là khen, và ID=1110 với liên từ tương phản ít gặp 'song'. "
        "Các lỗi còn lại chủ yếu thuộc ranh giới chủ quan của lối nói giảm tiếng Việt như 'cũng ổn'.",
    )


def build_slide_13_xai(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_content_chrome(
        slide,
        13,
        "12 · GIẢI THÍCH MÔ HÌNH (XAI)",
        "Trực quan hóa Attention Heatmap Thực tế trên Câu Tương phản",
    )

    # Left Hero Screenshot Card: real ui_tab2_attention.png
    add_card(
        slide,
        0.48,
        1.12,
        7.82,
        5.80,
        title="Ảnh chụp Trực tiếp Tab 2 — Streamlit Attention Heatmap (Live Model)",
        accent_color=C_INDIGO,
        title_size=12.5,
    )
    add_picture_fit(
        slide,
        SCREENSHOTS_DIR / "ui_tab2_attention.png",
        0.58,
        1.56,
        7.62,
        5.24,
        pad=0.04,
        border_color=C_DIVIDER,
    )

    # Right Quantitative XAI Analysis
    add_card(
        slide,
        8.48,
        1.12,
        4.37,
        5.80,
        title="Phân tích Định lượng Trọng số Attention",
        accent_color=C_TEAL,
        title_size=12.5,
    )
    add_rect(slide, 8.64, 1.60, 4.05, 0.56, fill_color=C_INDIGO_LIGHT, border_color=C_INDIGO_BORDER, rounded=True, radius=0.10)
    add_textbox(
        slide,
        8.72,
        1.63,
        3.89,
        0.50,
        text="“Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ”",
        size=10.8,
        bold=True,
        italic=True,
        color=C_INDIGO,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    xai_blocks = [
        (
            "BATTERY  →  Positive",
            "T2: 92.1% · T3: 98.1%",
            "BiLSTM dồn 94.8% vào trâu (53.9%) + Pin (41.0%), cụm camera = 0.0%. PhoBERT khóa chặt trâu (32.9%) + Pin (32.6%).",
            C_POS_FG,
            C_POS_BG,
            C_POS_BD,
        ),
        (
            "SCREEN  →  Positive",
            "T2: 95.2% · T3: 95.8%",
            "BiLSTM khóa màn (47.2%) + đẹp (32.1%) = 79.3%; PhoBERT tập trung màn (26.4%) + đẹp (24.6%) đạt độ tin cậy 95.8%.",
            C_POS_FG,
            C_POS_BG,
            C_POS_BD,
        ),
        (
            "CAMERA  →  Negative",
            "T2: 68.7% · T3: 76.8%",
            "BiLSTM dồn 98.5% vào đêm, chụp, quá, camera, tệ; PhoBERT dồn 93.4% vào vế sau liên từ “nhưng” — triệt tiêu lan truyền cực tính!",
            C_NEG_FG,
            C_NEG_BG,
            C_NEG_BD,
        ),
    ]
    xy = 2.28
    for pill_t, conf_t, desc_t, fg, bg, bd in xai_blocks:
        add_rect(slide, 8.64, xy, 4.05, 1.18, fill_color=C_CANVAS, border_color=bd, rounded=True, radius=0.07)
        add_pill(slide, 8.74, xy + 0.08, 1.88, 0.28, pill_t, fg, bg, size=9.5, bold=True)
        add_textbox(slide, 10.66, xy + 0.08, 1.96, 0.28, conf_t, size=9.0, bold=True, color=C_MUTED, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE, margin=(0, 0, 0, 0))
        add_textbox(slide, 8.74, xy + 0.40, 3.85, 0.74, desc_t, size=10.5, color=C_BODY, line_spacing=1.15, margin=(0, 0, 0, 0))
        xy += 1.28

    # Mathematical sanity badge
    add_rect(slide, 8.64, 6.18, 4.05, 0.58, fill_color=C_NAVY, rounded=True, radius=0.08)
    add_textbox(
        slide,
        8.72,
        6.21,
        3.89,
        0.52,
        text="Kiểm chứng toán học: ∑_t α_{a,t} = 1.0000 (sai số 0.0)\nGộp subword @@ fastBPE về cấp từ hoàn chỉnh",
        size=10.0,
        bold=True,
        color=C_TEAL_BORDER,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        line_spacing=1.18,
    )

    set_speaker_notes(
        slide,
        "Slide 13 trình chiếu ảnh chụp thật từ Tab 2 Streamlit trên câu tương phản 'Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ'. "
        "Số liệu định lượng khớp trực tiếp trên ảnh chứng minh 10-Query Attention triệt tiêu hoàn toàn lan truyền cực tính: "
        "BATTERY (BiLSTM 92.1% / PhoBERT 98.1%) dồn 94.8% vào 'trâu' + 'Pin' (0.0% trên cụm camera), "
        "SCREEN (95.2% / 95.8%) khóa chặt 'màn' + 'đẹp', và CAMERA (68.7% / 76.8%) dồn tới 98.5% (BiLSTM) và 93.4% (PhoBERT) vào mệnh đề sau liên từ 'nhưng'.",
    )


def build_slide_14_demo(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_content_chrome(
        slide,
        14,
        "13 · DEMO HỆ THỐNG TRỰC QUAN",
        "Ứng dụng Demo Streamlit 4 Tab (Live UI) & Đánh đổi Độ trễ",
    )

    # Left Hero Screenshot: Tab 1 (3-Tier Comparison)
    add_card(
        slide,
        0.48,
        1.12,
        6.68,
        4.52,
        title="Tab 1 · Dự đoán Song song 3 Tầng & Vết Tiền xử lý 7 Bước",
        accent_color=C_INDIGO,
        title_size=12.0,
    )
    add_picture_fit(
        slide,
        SCREENSHOTS_DIR / "ui_tab1_comparison.png",
        0.58,
        1.54,
        6.48,
        4.00,
        pad=0.03,
        border_color=C_DIVIDER,
    )

    # Right Stacked Screenshots: Tab 3 (Benchmark) + Tab 4 (Error Explorer)
    add_card(
        slide,
        7.34,
        1.12,
        5.51,
        2.19,
        title="Tab 3 · Benchmark 7 Mô hình & Plotly Tương tác",
        accent_color=C_TEAL,
        title_size=11.2,
    )
    add_picture_fit(
        slide,
        SCREENSHOTS_DIR / "ui_tab3_benchmark.png",
        7.40,
        1.44,
        5.39,
        1.82,
        pad=0.01,
        border_color=C_DIVIDER,
    )

    add_card(
        slide,
        7.34,
        3.45,
        5.51,
        2.19,
        title="Tab 4 · Khám phá Lỗi Ngôn ngữ học (12 Lát cắt)",
        accent_color=C_INDIGO,
        title_size=11.2,
    )
    add_picture_fit(
        slide,
        SCREENSHOTS_DIR / "ui_tab4_errors.png",
        7.40,
        3.77,
        5.39,
        1.82,
        pad=0.01,
        border_color=C_DIVIDER,
    )

    # Bottom Latency & Deployment Bar (3 Tiers)
    t1_ms = m["summary"]["models"]["classical_svm"]["inference_time_ms_per_sample"]
    t2_ms = m["summary"]["models"]["bilstm_attention"]["inference_time_ms_per_sample"]
    t3_ms = m["summary"]["models"]["phobert_multitask"]["inference_time_ms_per_sample"]

    deploy_cards = [
        ("Tầng 1 · Classical SVM", f"{t1_ms:.2f} ms / mẫu (CPU)", "25 MB · Lọc sơ bộ hàng triệu dòng siêu tốc", C_SLATE_BADGE),
        ("Tầng 2 · BiLSTM + Aspect-Attn", f"{t2_ms:.2f} ms / mẫu (GPU)", "3.99M params (16 MB) · 96.8% F1 Tầng 3 · Tối ưu Edge", C_INDIGO),
        ("Tầng 3 · PhoBERT Multi-Task", f"{t3_ms:.2f} ms GPU · ~159 ms CPU", "137.4M params · Độ chính xác #1 (84.64% Joint F1)", C_TEAL),
    ]
    dw = 4.00
    dgap = 0.185
    for i, (tname, lat, note, acc) in enumerate(deploy_cards):
        x = 0.48 + i * (dw + dgap)
        add_card(slide, x, 5.78, dw, 1.14, accent_color=acc)
        add_textbox(slide, x + 0.14, 5.89, dw - 0.28, 0.28, tname, size=11.2, bold=True, color=C_NAVY, margin=(0, 0, 0, 0))
        add_textbox(slide, x + 0.14, 6.18, dw - 0.28, 0.32, lat, size=13.5, bold=True, color=acc, margin=(0, 0, 0, 0))
        add_textbox(slide, x + 0.14, 6.54, dw - 0.28, 0.32, note, size=10.0, color=C_MUTED, margin=(0, 0, 0, 0))

    set_speaker_notes(
        slide,
        "Slide 14 hiển thị 3 màn hình thật còn lại của ứng dụng Streamlit (Tab 1 so sánh 3 tầng + vết tiền xử lý, Tab 3 Benchmark Plotly và Tab 4 Khám phá lỗi 12 lát cắt) "
        "cùng phổ đánh đổi độ trễ thực tế: SVM 3.13 ms, BiLSTM+Attn 9.37 ms (tối ưu triển khai Edge) và PhoBERT Multi-Task 54.81 ms GPU. "
        "Nếu thuyết trình gói 15 phút, chuyển sang cửa sổ trình duyệt chạy Demo Live tại bước này.",
    )


def build_slide_15_qa_conclusion(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_content_chrome(
        slide,
        15,
        "14 · KIỂM THỬ & KẾT LUẬN",
        "Kiểm thử Tự động (55/55 PASS), Đóng góp Chính & Hướng Mở rộng",
    )

    # Top QA Matrix Card
    add_card(
        slide,
        0.48,
        1.10,
        12.37,
        2.32,
        title="Ma trận Kiểm thử Chất lượng Phần mềm & Nghiệm thu Tự động (100% PASS)",
        accent_color=C_POS_FG,
        title_size=12.5,
    )
    qa_rows = [
        ("tests/test_preprocess.py", "16 / 16", "NFC, dấu thanh, kéo dài quáaaaa→quá, 247+93 teencode, 11,122 mẫu (0 exact leakage)", "PASS"),
        ("tests/test_metrics.py", "12 / 12", "AD / Polarity / Joint F1 khớp tính tay (< 1e-6), McNemar exact & χ², JSON round-trip", "PASS"),
        ("tests/test_models.py", "20 / 20", "Attention ∑α=1.0, pad=0.0, ViT5 50-vec round-trip, tái tính độc lập 6 checkpoints", "PASS"),
        ("tests/test_e2e_inference.py", "7 / 7", "UnifiedABSAPredictor 3 tầng (CPU), confidence==probs[y], báo cáo & 6 biểu đồ 300-DPI", "PASS"),
        ("Streamlit + Static Audit", "39 tệp .py", "HTTP 200 OK (/ & /_stcore/health), AppTest 0 lỗi (4 tabs), 39/39 py_compile sạch", "PASS"),
    ]
    add_styled_table(
        slide,
        0.62,
        1.54,
        12.09,
        1.78,
        headers=["Bộ kiểm thử / Hạng mục", "Quy mô", "Phạm vi Xác thực Tự động", "Trạng thái"],
        rows=qa_rows,
        col_widths=[2.70, 1.20, 7.24, 0.95],
        font_size=10.0,
        header_size=10.0,
        highlight_rows={4: (C_POS_BG, C_POS_FG, True)},
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.CENTER],
        header_fill=C_NAVY,
    )

    # Bottom Left: Key Contributions
    add_card(
        slide,
        0.48,
        3.58,
        6.08,
        3.32,
        title="4 Đóng góp Khoa học & Kỹ thuật Chính",
        accent_color=C_INDIGO,
        title_size=13.0,
    )
    add_rich_paragraphs(
        slide,
        0.64,
        4.08,
        5.76,
        2.70,
        items=[
            [("1. Hệ thống Thuần NLP hoàn chỉnh: ", True, C_NAVY), ("11,122 mẫu UIT-ViSFD (0 leakage), 0 phụ thuộc LLM API thương mại, sẵn sàng vận hành nội bộ.", False, C_BODY)],
            [("2. Đường ống 7 bước & 7 mô hình đối chứng: ", True, C_NAVY), ("Khẳng định vai trò Teencode (+1.22%), 10-Query Attention & chứng minh kiến trúc ≥ backbone.", False, C_BODY)],
            [("3. Tối ưu GPU phổ thông 4.04×: ", True, C_INDIGO), ("Đạt 84.64% Joint F1, 50.67% Exact Review, giải cứu STORAGE (0% → 63.33%) trên MX570 2 GB.", False, C_BODY)],
            [("4. Phân tích lỗi & XAI toàn diện: ", True, C_TEAL_DARK), ("Giảm −80.9% lỗi đảo cực tính trên 12 lát cắt + Ứng dụng Streamlit 4 tab minh bạch.", False, C_BODY)],
        ],
        size=12.0,
        bullet_prefix=None,
        line_spacing=1.18,
        space_after=7.0,
    )

    # Bottom Right: Limitations & Future Work
    add_card(
        slide,
        6.77,
        3.58,
        6.08,
        3.32,
        title="Hạn chế Hiện tại & 4 Hướng Phát triển Tương lai",
        accent_color=C_TEAL,
        title_size=13.0,
    )
    add_rich_paragraphs(
        slide,
        6.93,
        4.08,
        5.76,
        2.70,
        items=[
            [("1. Fine-tune đầy đủ ViT5-base & PhoBERT-large: ", True, C_NAVY), ("Trên GPU ≥ 12–24 GB để đối sánh trực diện mô hình sinh (generative) và phân biệt.", False, C_BODY)],
            [("2. Xử lý đuôi dài STORAGE & lớp Neutral: ", True, C_NAVY), ("Augmentation bảo toàn khía cạnh & Ordinal / Earth Mover's Loss thu hẹp 398 lỗi Neutral.", False, C_BODY)],
            [("3. Chuyển giao đa miền VLSP-2018 & ASTE: ", True, C_TEAL_DARK), ("Mở rộng sang Nhà hàng/Khách sạn qua vlsp_adapter.py và trích xuất bộ ba Aspect–Opinion–Sentiment.", False, C_BODY)],
            [("4. Knowledge Distillation cho Edge: ", True, C_INDIGO), ("Chưng cất tri thức từ PhoBERT (84.64%) sang BiLSTM (9.37 ms) cho hệ thống thời gian thực.", False, C_BODY)],
        ],
        size=12.0,
        bullet_prefix=None,
        line_spacing=1.18,
        space_after=7.0,
    )

    set_speaker_notes(
        slide,
        "Slide 15 tổng kết chất lượng kỹ thuật với 55/55 bài kiểm thử tự động PASS, 39/39 tệp Python biên dịch sạch và Streamlit HTTP 200 OK. "
        "Nhắc lại ngắn gọn 4 đóng góp chính và 4 hướng mở rộng thực tế: ViT5-base, Ordinal Loss cho Neutral/STORAGE, chuyển giao liên miền VLSP-2018 và Knowledge Distillation.",
    )


def build_slide_16_closing(prs: Presentation, m: Dict[str, Any]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_NAVY)

    # Mirror Slide 1 geometric Navy/Indigo/Teal aesthetic
    add_rect(slide, 0.0, 0.0, 13.333, 0.09, fill_color=C_TEAL)
    add_rect(slide, 0.0, 7.41, 13.333, 0.09, fill_color=C_INDIGO)
    add_rect(slide, 11.45, 0.09, 1.883, 7.32, fill_color=RGBColor(0x13, 0x20, 0x3A))
    add_rect(slide, 12.25, 0.09, 1.083, 3.6, fill_color=C_INDIGO)
    add_rect(slide, 12.60, 3.69, 0.733, 3.72, fill_color=C_TEAL_DARK)
    add_rect(slide, 11.45, 0.09, 0.05, 7.32, fill_color=C_TEAL)

    # Badge
    add_pill(
        slide,
        0.78,
        0.82,
        4.20,
        0.38,
        "VIETNAMESE ABSA  ·  UIT-ViSFD  ·  PURE NLP",
        fg=C_WHITE,
        bg=C_TEAL,
        size=10.5,
        bold=True,
    )

    # Big Thank You Headline
    add_textbox(
        slide,
        0.78,
        1.42,
        10.2,
        1.10,
        text="Trân trọng Cảm ơn & Hỏi Đáp (Q&A)",
        size=36.0,
        bold=True,
        color=C_DARK_TEXT,
        margin=(0.0, 0.0, 0.0, 0.0),
    )
    add_textbox(
        slide,
        0.78,
        2.46,
        10.3,
        0.48,
        text="Sẵn sàng trình diễn Demo Live Streamlit 4 Tab & giải đáp câu hỏi từ Quý Hội đồng.",
        size=15.0,
        color=C_DARK_SUB,
        margin=(0.0, 0.0, 0.0, 0.0),
    )
    add_rect(slide, 0.78, 3.06, 2.4, 0.06, fill_color=C_TEAL)

    # 3 Hero Takeaway Metric Cards (balanced tight height)
    best_f1 = pct(m["summary"]["models"]["phobert_multitask"]["summary"]["joint_micro_f1"])
    takeaways = [
        (best_f1, "Joint Micro-F1 (PhoBERT Multi-Task)", "+9.42% vs Tầng 1 · +4.56% vs Vanilla\n50.67% Exact Review · p ≪ 0.001", RGBColor(0x34, 0xD3, 0x99)),
        ("−80.9%", "Giảm Lỗi Đảo Cực tính (Pos ↔ Neg)", "Từ 351 → 67 ô (0.30% trên 22,240 ô)\nGiải cứu STORAGE: 0.00% → 63.33%", RGBColor(0x60, 0xA5, 0xFA)),
        ("4.04×", "Tăng tốc Fine-tune trên MX570 2 GB", "46.0 → 11.4 phút/epoch (1,327 MB VRAM)\n55/55 Tests Tự động PASS · XAI Live", RGBColor(0xFB, 0xBF, 0x24)),
    ]
    cw = 3.22
    cgap = 0.24
    for i, (val, lbl, sub, acc) in enumerate(takeaways):
        add_kpi_card(
            slide,
            0.78 + i * (cw + cgap),
            3.52,
            cw,
            1.52,
            val,
            lbl,
            accent=acc,
            dark=True,
            sublabel=sub,
            val_size=28.0,
        )

    # Bottom command / artifacts bar
    add_rect(
        slide,
        0.78,
        5.50,
        10.14,
        1.04,
        fill_color=C_NAVY_CARD,
        border_color=C_NAVY_BORDER,
        rounded=True,
        radius=0.07,
    )
    add_rich_paragraphs(
        slide,
        1.00,
        5.66,
        9.70,
        0.74,
        items=[
            [
                ("Demo Live: ", True, C_TEAL_BORDER),
                ("streamlit run app/streamlit_app.py   ", False, C_DARK_TEXT),
                ("|   Kiểm thử: ", True, C_TEAL_BORDER),
                ("pytest tests/ -v (55/55 PASS)", False, C_DARK_TEXT),
            ],
            [
                ("Báo cáo: ", True, C_TEAL_BORDER),
                ("REPORT.md   ", False, C_DARK_TEXT),
                ("|   Kịch bản bảo vệ & Top 12 Q&A: ", True, C_TEAL_BORDER),
                ("presentation/PRESENTATION_GUIDE.md", False, C_DARK_TEXT),
            ],
        ],
        size=11.8,
        bullet_prefix=None,
        line_spacing=1.35,
        space_after=4.0,
    )

    set_speaker_notes(
        slide,
        "Cảm ơn quý Thầy Cô Hội đồng đã lắng nghe. Giữ nguyên 3 con số đinh trên màn hình (84.64% Joint F1, giảm −80.9% lỗi đảo cực tính, tăng tốc 4.04× trên MX570 2 GB) "
        "để hội đồng đối chiếu trong suốt phần hỏi đáp Q&A.",
    )


# ---------------------------------------------------------------------------
# Slide-to-PNG Rendering via PowerPoint COM (Windows)
# ---------------------------------------------------------------------------
def render_slides_to_png(
    pptx_path: Path, out_dir: Path, width: int = 1920, height: int = 1080
) -> List[Path]:
    """Export every slide of pptx_path to crisp PNG via native PowerPoint COM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_png in out_dir.glob("slide_*.png"):
        old_png.unlink()

    ps_script = f"""
$ErrorActionPreference = 'Stop'
$pptx = '{str(pptx_path.resolve())}'
$outDir = '{str(out_dir.resolve())}'
$ppt = $null
$prs = $null
try {{
    $ppt = New-Object -ComObject PowerPoint.Application
    $prs = $ppt.Presentations.Open($pptx, -1, 0, 0)
    $count = $prs.Slides.Count
    for ($i = 1; $i -le $count; $i++) {{
        $slide = $prs.Slides.Item($i)
        $fname = Join-Path $outDir ('slide_{{0:D2}}.png' -f $i)
        $slide.Export($fname, 'PNG', {width}, {height})
    }}
    Write-Output "EXPORTED_SLIDES=$count"
}} finally {{
    if ($prs -ne $null) {{
        try {{ $prs.Close() }} catch {{}}
        [System.Runtime.InteropServices.Marshal]::ReleaseComObject($prs) | Out-Null
    }}
    if ($ppt -ne $null) {{
        try {{ $ppt.Quit() }} catch {{}}
        [System.Runtime.InteropServices.Marshal]::ReleaseComObject($ppt) | Out-Null
    }}
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}}
"""
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"PowerPoint COM export failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
        )
    return sorted(out_dir.glob("slide_*.png"))


# ---------------------------------------------------------------------------
# Main Build Entrypoint
# ---------------------------------------------------------------------------
def build_presentation(output_path: Path = OUTPUT_PPTX) -> Path:
    metrics = load_project_metrics()

    # Verify all 6 figures + 4 real screenshots exist before building
    required_images = [
        FIGURES_DIR / "eda_aspect_polarity_dist.png",
        FIGURES_DIR / "model_comparison_bar.png",
        FIGURES_DIR / "per_aspect_f1_heatmap.png",
        FIGURES_DIR / "ablation_study.png",
        FIGURES_DIR / "linguistic_error_slices.png",
        FIGURES_DIR / "confusion_matrix_best.png",
        SCREENSHOTS_DIR / "ui_tab1_comparison.png",
        SCREENSHOTS_DIR / "ui_tab2_attention.png",
        SCREENSHOTS_DIR / "ui_tab3_benchmark.png",
        SCREENSHOTS_DIR / "ui_tab4_errors.png",
    ]
    missing = [str(p) for p in required_images if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required real figure/screenshot assets:\n  - "
            + "\n  - ".join(missing)
        )

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    set_theme_font_montserrat(prs)

    builders = [
        build_slide_01_cover,
        build_slide_02_problem,
        build_slide_03_eda,
        build_slide_04_preprocessing,
        build_slide_05_architecture,
        build_slide_06_tier1,
        build_slide_07_tier2,
        build_slide_08_tier3,
        build_slide_09_results,
        build_slide_10_aspects_cm,
        build_slide_11_ablation,
        build_slide_12_errors,
        build_slide_13_xai,
        build_slide_14_demo,
        build_slide_15_qa_conclusion,
        build_slide_16_closing,
    ]
    for fn in builders:
        fn(prs, metrics)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the 16-slide Vietnamese ABSA (UIT-ViSFD) PowerPoint deck."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PPTX,
        help="Output .pptx file path.",
    )
    parser.add_argument(
        "--render-previews",
        action="store_true",
        help="Also export slide_01.png .. slide_16.png via PowerPoint COM.",
    )
    args = parser.parse_args()

    out = build_presentation(args.output)
    print(f"[OK] Built {TOTAL_SLIDES}-slide deck: {out} ({out.stat().st_size:,} bytes)")

    if args.render_previews:
        pngs = render_slides_to_png(out, PREVIEWS_DIR)
        print(f"[OK] Rendered {len(pngs)} PNG previews to: {PREVIEWS_DIR}")


if __name__ == "__main__":
    main()
