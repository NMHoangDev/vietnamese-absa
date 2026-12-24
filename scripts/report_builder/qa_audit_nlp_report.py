# -*- coding: utf-8 -*-
"""
Automated QA Audit & PDF Visual Preview Generator
Báo Cáo Học Thuật VKU — Vietnamese ABSA & ViPulse (B&W Print-First)
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf  # PyMuPDF
from docx import Document
from lxml import etree

DOCX_PATH = Path(r"e:\Agent_Staff\vietnamese-absa\reports\BaoCao_NLP_Vietnamese_ABSA_ViPulse_23IT086.docx")
PDF_PATH = Path(r"e:\Agent_Staff\vietnamese-absa\reports\BaoCao_NLP_Vietnamese_ABSA_ViPulse_23IT086.pdf")
PREVIEW_DIR = Path(r"e:\Agent_Staff\vietnamese-absa\reports\pdf_qa_previews")
FIG_DIR = Path(r"e:\Agent_Staff\vietnamese-absa\reports\figures_bw")

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
FORBIDDEN_TERMS = [
    "edubot",
    "pmbok",
    "võ văn lường",
    "quản lí dự án",
    "tháng 10 năm 2026",
    "phi, hùng",
    "chương 5",
    "▸",
    "####",
]
CIT_RE = re.compile(r"\[(\d+)\]")
EXPECTED_REFS = set(range(1, 9))


def main() -> int:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    print("=" * 68)
    print("VKU ACADEMIC REPORT AUTOMATED QA AUDIT")
    print("=" * 68)

    if not DOCX_PATH.exists():
        print(f"[FAIL] Missing DOCX: {DOCX_PATH}")
        return 1
    if not PDF_PATH.exists():
        print(f"[FAIL] Missing PDF: {PDF_PATH}")
        return 1

    figs = sorted(FIG_DIR.glob("*.png"))
    print(f"[CHECK] B&W figures in {FIG_DIR.name}: {len(figs)}")
    if len(figs) != 20:
        failures.append(f"Expected 20 figures, found {len(figs)}")

    doc = Document(str(DOCX_PATH))

    # 1. Table audit: zero 1x1 callout boxes
    single_cell_tables = []
    for idx, t in enumerate(doc.tables):
        if len(t.rows) == 1 and len(t.columns) == 1:
            single_cell_tables.append((idx, t.cell(0, 0).text[:60]))
    print(f"[CHECK] Total tables: {len(doc.tables)} | 1x1 callout boxes: {len(single_cell_tables)}")
    if single_cell_tables:
        failures.append(f"Found {len(single_cell_tables)} 1x1 callout tables: {single_cell_tables}")

    # 2. Headings audit
    h5s = [p.text.strip() for p in doc.paragraphs if p.style.name == "Heading 5" and p.text.strip()]
    h6s = [p.text.strip() for p in doc.paragraphs if p.style.name == "Heading 6" and p.text.strip()]
    h1s = [p.text.strip() for p in doc.paragraphs if p.style.name == "Heading 1" and p.text.strip()]
    print(f"[CHECK] Heading 1: {len(h1s)} -> {h1s}")
    print(f"[CHECK] Heading 5 (LOF captions): {len(h5s)} | Heading 6 (LOT captions): {len(h6s)}")
    if len(h5s) != 20:
        failures.append(f"Expected 20 Heading 5 captions, got {len(h5s)}")

    # 3. Split body vs References for citation check
    in_refs = False
    prose_cits: list[int] = []
    caption_cits: list[tuple[str, str]] = []
    table_cits: list[tuple[int, str]] = []
    ref_ids_found: set[int] = set()
    forbidden_hits: list[tuple[str, str]] = []
    latex_hits: list[str] = []

    for p in doc.paragraphs:
        txt = p.text
        low = txt.lower()
        style = p.style.name

        if style == "Heading 1" and "TÀI LIỆU THAM KHẢO" in txt.upper():
            in_refs = True
            continue

        for term in FORBIDDEN_TERMS:
            if term in low:
                # Ignore TOC entries if any legacy? There shouldn't be any anywhere.
                forbidden_hits.append((term, txt[:80]))

        if "$" in txt:
            latex_hits.append(txt[:90])

        if style in ("Heading 5", "Heading 6"):
            if CIT_RE.search(txt):
                caption_cits.append((style, txt[:80]))
            continue

        if in_refs:
            m = re.match(r"^\s*\[(\d+)\]", txt)
            if m:
                ref_ids_found.add(int(m.group(1)))
        else:
            # Skip TOC paragraph text from citation counting
            if style.startswith("TOC") or style.startswith("toc"):
                continue
            for m in CIT_RE.finditer(txt):
                val = int(m.group(1))
                # Ignore numeric labels like [0], [1] only? Wait: check all [n] in prose
                prose_cits.append(val)

    for ti, t in enumerate(doc.tables):
        for r in t.rows:
            for c in r.cells:
                txt = c.text
                low = txt.lower()
                for term in FORBIDDEN_TERMS:
                    if term in low:
                        forbidden_hits.append((term, f"Table#{ti}: {txt[:60]}"))
                if "$" in txt:
                    latex_hits.append(f"Table#{ti}: {txt[:60]}")
                for m in CIT_RE.finditer(txt):
                    table_cits.append((ti, m.group(0) + " in " + txt[:45]))

    cited_set = set(prose_cits)
    phantom = sorted(cited_set - ref_ids_found)
    orphan = sorted(ref_ids_found - cited_set)
    print(f"[CHECK] References listed: {sorted(ref_ids_found)}")
    print(f"[CHECK] Prose citations: total={len(prose_cits)}, counts={dict(sorted(Counter(prose_cits).items()))}")
    print(f"[CHECK] Phantom citations: {phantom} | Orphan refs: {orphan}")
    print(f"[CHECK] Citations in H5/H6 captions: {len(caption_cits)} | in Tables: {len(table_cits)}")

    if ref_ids_found != EXPECTED_REFS:
        failures.append(f"Ref IDs mismatch: found {sorted(ref_ids_found)}, expected {sorted(EXPECTED_REFS)}")
    if phantom:
        failures.append(f"Phantom citations found: {phantom}")
    if orphan:
        failures.append(f"Orphan references found: {orphan}")
    if caption_cits:
        failures.append(f"Citations inside captions: {caption_cits}")
    if table_cits:
        failures.append(f"Citations inside tables: {table_cits}")
    if len(prose_cits) > 24:
        failures.append(f"Too many prose citations ({len(prose_cits)} > 24)")

    print(f"[CHECK] Forbidden EduBot/legacy term hits: {len(forbidden_hits)}")
    if forbidden_hits:
        failures.append(f"Forbidden terms: {forbidden_hits[:10]}")

    print(f"[CHECK] Raw LaTeX '$' hits: {len(latex_hits)}")
    if latex_hits:
        failures.append(f"Raw '$' found: {latex_hits[:10]}")

    # 4. Native OMML XML math count
    body_xml = doc.element.body
    omml_nodes = body_xml.xpath(".//*[local-name()='oMath']")
    print(f"[CHECK] Native Word OMML (m:oMath) equations: {len(omml_nodes)}")
    if len(omml_nodes) < 15:
        failures.append(f"Expected >= 15 OMML equations, found {len(omml_nodes)}")

    # 5. Embedded images count
    blips = body_xml.xpath(".//*[local-name()='blip']")
    print(f"[CHECK] Embedded image blips in DOCX: {len(blips)} (template logos + 20 report figures)")

    # 6. PDF Inspection & Error Check
    pdf = pymupdf.open(str(PDF_PATH))
    num_pages = len(pdf)
    pdf_field_errors: list[tuple[int, str]] = []
    page_texts: list[str] = []
    for pno in range(num_pages):
        txt = pdf[pno].get_text("text")
        page_texts.append(txt)
        for bad in ("Error!", "Lỗi!", "Bookmark not defined", "Reference source not found"):
            if bad.lower() in txt.lower():
                pdf_field_errors.append((pno + 1, bad))

    print(f"[CHECK] PDF pages: {num_pages} | size: {PDF_PATH.stat().st_size // 1024} KB | field errors: {len(pdf_field_errors)}")
    if pdf_field_errors:
        failures.append(f"PDF Word field errors: {pdf_field_errors}")

    # 7. Pick 6 representative pages for visual QA
    def find_page(keywords: list[str], fallback: int, start_idx: int = 12) -> int:
        for idx in range(start_idx, len(page_texts)):
            tl = page_texts[idx].lower()
            if all(k.lower() in tl for k in keywords):
                return idx
        return min(fallback, num_pages - 1)

    picks = [
        ("qa_01_cover.png", 0, "Cover Page"),
        ("qa_02_toc_or_lof.png", find_page(["mục lục"], 5, start_idx=4), "TOC / Front Matter"),
        ("qa_03_train_csv_snapshot.png", find_page(["hình 2-1"], 16, start_idx=12), "Train.csv Data Snapshot"),
        ("qa_04_omml_formula.png", find_page(["(3.1)", "(3.2)"], 23, start_idx=12), "OMML Formulas (3.1)-(3.3)"),
        ("qa_05_bw_chart_comparison.png", find_page(["hình 3-2"], 24, start_idx=12), "B&W Hatched Model Comparison Chart"),
        ("qa_06_demo_app_screenshot.png", find_page(["hình 4-4"], num_pages - 6, start_idx=12), "Grayscale ViPulse Demo Screenshot"),
    ]
    # Clear old previews
    for old in PREVIEW_DIR.glob("*.png"):
        old.unlink()

    rendered_info = []
    for fname, p_idx, desc in picks:
        page = pdf[p_idx]
        pix = page.get_pixmap(dpi=150, colorspace=pymupdf.csRGB)
        out = PREVIEW_DIR / fname
        pix.save(str(out))
        rendered_info.append({"file": fname, "page": p_idx + 1, "desc": desc, "kb": out.stat().st_size // 1024})
        print(f"  [PNG] {fname} <- PDF page {p_idx + 1}/{num_pages} ({desc}) [{out.stat().st_size // 1024} KB]")

    summary = {
        "docx_path": str(DOCX_PATH),
        "docx_kb": DOCX_PATH.stat().st_size // 1024,
        "pdf_path": str(PDF_PATH),
        "pdf_kb": PDF_PATH.stat().st_size // 1024,
        "pdf_pages": num_pages,
        "figures_count": len(figs),
        "tables_total": len(doc.tables),
        "single_cell_tables": len(single_cell_tables),
        "h1_count": len(h1s),
        "h5_count": len(h5s),
        "h6_count": len(h6s),
        "omml_count": len(omml_nodes),
        "blips_count": len(blips),
        "prose_citations_total": len(prose_cits),
        "refs_listed": sorted(ref_ids_found),
        "phantom_citations": phantom,
        "orphan_refs": orphan,
        "forbidden_hits": len(forbidden_hits),
        "latex_hits": len(latex_hits),
        "pdf_field_errors": len(pdf_field_errors),
        "rendered_previews": rendered_info,
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
    }
    report_json = PREVIEW_DIR / "qa_audit_summary.json"
    report_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("-" * 68)
    if failures:
        print("QA RESULT: FAIL")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("QA RESULT: 100% PASS — READY FOR VISUAL INSPECTION & HANDOVER!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
