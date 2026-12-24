"""Automated QA & integrity tests for Presentation Deck, Live UI Screenshots, Guide & Acceptance Report.

Verifies:
1. All 4 live Streamlit UI screenshots (`outputs/screenshots/ui_tab*.png`) exist and are valid high-res PNGs.
2. `presentation/Vietnamese_ABSA_Presentation.pptx` loads cleanly via `python-pptx`, uses 16:9 widescreen
   dimensions, has 15-16 slides, applies `Montserrat` typography consistently, embeds all 6 academic figures
   and all 4 Streamlit UI screenshots without aspect-ratio distortion, provides Vietnamese speaker notes on
   every slide, contains zero placeholder tokens, and matches measured `comparison_summary.json` metrics.
3. Rendered slide previews exist in `presentation/slide_previews/` for every slide.
4. `presentation/PRESENTATION_GUIDE.md` and `ACCEPTANCE_REPORT.md` exist, contain zero placeholders,
   and match 100% of real measured numbers from `outputs/metrics/comparison_summary.json`.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Dict, List, Set

import pytest
from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Inches

from src.config import FIGURES_DIR, METRICS_DIR, OUTPUTS_DIR, PROJECT_ROOT


PRESENTATION_DIR = PROJECT_ROOT / "presentation"
PPTX_PATH = PRESENTATION_DIR / "Vietnamese_ABSA_Presentation.pptx"
GUIDE_PATH = PRESENTATION_DIR / "PRESENTATION_GUIDE.md"
PREVIEWS_DIR = PRESENTATION_DIR / "slide_previews"
ACCEPTANCE_PATH = PROJECT_ROOT / "ACCEPTANCE_REPORT.md"
SCREENSHOTS_DIR = OUTPUTS_DIR / "screenshots"

EXPECTED_FIGURES = [
    "eda_aspect_polarity_dist.png",
    "model_comparison_bar.png",
    "per_aspect_f1_heatmap.png",
    "ablation_study.png",
    "linguistic_error_slices.png",
    "confusion_matrix_best.png",
]

EXPECTED_SCREENSHOTS = [
    "ui_tab1_comparison.png",
    "ui_tab2_attention.png",
    "ui_tab3_benchmark.png",
    "ui_tab4_errors.png",
]

PRIMARY_TIERS = ["classical_svm", "bilstm_attention", "phobert_multitask"]
PLACEHOLDER_RE = re.compile(
    r"\b(?:TBD|TODO|FIXME|Lorem|ipsum|XX\.XX|PLACEHOLDER)\b|\[insert",
    re.IGNORECASE,
)
DISALLOWED_DEFAULT_FONTS = {"calibri", "arial", "times new roman", "cambria", "comic sans ms"}


def _iter_shapes_recursive(shapes):
    """Yield all shapes including those nested inside GROUP shapes."""
    for shape in shapes:
        yield shape
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_shapes_recursive(shape.shapes)


def _extract_shape_text_and_fonts(shape) -> tuple[List[str], List[str]]:
    """Collect text strings and explicit font names from a shape (text frame or table)."""
    texts: List[str] = []
    fonts: List[str] = []

    def _collect_text_frame(tf) -> None:
        for para in tf.paragraphs:
            if para.font is not None and para.font.name:
                if para.text.strip():
                    fonts.append(para.font.name)
            for run in para.runs:
                if run.text and run.text.strip():
                    texts.append(run.text)
                    if run.font is not None and run.font.name:
                        fonts.append(run.font.name)
                    elif para.font is not None and para.font.name:
                        fonts.append(para.font.name)

    if getattr(shape, "has_text_frame", False):
        _collect_text_frame(shape.text_frame)
    if getattr(shape, "has_table", False):
        for row in shape.table.rows:
            for cell in row.cells:
                _collect_text_frame(cell.text_frame)
    return texts, fonts


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TestStreamlitScreenshots:
    """Verify all 4 real live Streamlit UI screenshots exist and are crisp high-res PNGs."""

    @pytest.mark.parametrize("filename", EXPECTED_SCREENSHOTS)
    def test_screenshot_exists_and_valid_highres_png(self, filename: str) -> None:
        path = SCREENSHOTS_DIR / filename
        assert path.exists(), f"Missing Streamlit screenshot: {path}"
        assert path.stat().st_size > 20_000, f"Screenshot suspiciously small: {path}"

        with Image.open(path) as img:
            assert img.format == "PNG", f"Expected PNG format for {filename}, got {img.format}"
            w, h = img.size
            assert w >= 1000, f"Screenshot {filename} width too narrow ({w}px < 1000px)"
            assert h >= 500, f"Screenshot {filename} height too short ({h}px < 500px)"


class TestPresentationDeck:
    """Comprehensive structural, typography, image, speaker-note & metric audit of the .pptx deck."""

    @pytest.fixture(scope="class")
    @classmethod
    def prs(cls) -> Presentation:
        assert PPTX_PATH.exists(), f"Missing presentation deck: {PPTX_PATH}"
        assert PPTX_PATH.stat().st_size > 500_000, "PPTX appears unexpectedly small (missing embedded images?)"
        return Presentation(str(PPTX_PATH))

    def test_slide_count_and_widescreen_16_9(self, prs: Presentation) -> None:
        n_slides = len(prs.slides)
        assert 15 <= n_slides <= 16, f"Expected 15-16 slides, got {n_slides}"

        width_in = prs.slide_width / Inches(1)
        height_in = prs.slide_height / Inches(1)
        assert width_in == pytest.approx(13.333, abs=0.05), f"Unexpected slide width: {width_in:.3f} in"
        assert height_in == pytest.approx(7.5, abs=0.05), f"Unexpected slide height: {height_in:.3f} in"

    def test_montserrat_typography_consistency(self, prs: Presentation) -> None:
        total_font_tags = 0
        montserrat_tags = 0
        disallowed_found: List[tuple[int, str]] = []

        for idx, slide in enumerate(prs.slides, start=1):
            slide_fonts: List[str] = []
            for shape in _iter_shapes_recursive(slide.shapes):
                _, fonts = _extract_shape_text_and_fonts(shape)
                slide_fonts.extend(fonts)

            assert any("montserrat" in f.lower() for f in slide_fonts), (
                f"Slide {idx} does not use Montserrat font! Found fonts: {set(slide_fonts)}"
            )
            for fname in slide_fonts:
                total_font_tags += 1
                low = fname.strip().lower()
                if "montserrat" in low:
                    montserrat_tags += 1
                if low in DISALLOWED_DEFAULT_FONTS:
                    disallowed_found.append((idx, fname))

        assert total_font_tags > 100, f"Too few styled text runs found ({total_font_tags})"
        assert not disallowed_found, f"Disallowed default fonts found: {disallowed_found[:10]}"
        ratio = montserrat_tags / max(1, total_font_tags)
        assert ratio >= 0.95, (
            f"Montserrat usage ratio too low: {montserrat_tags}/{total_font_tags} ({ratio:.1%})"
        )

    def test_embedded_figures_and_screenshots_without_distortion(self, prs: Presentation) -> None:
        embedded_hashes: Set[str] = set()
        picture_count = 0
        distorted: List[str] = []

        for idx, slide in enumerate(prs.slides, start=1):
            for shape in _iter_shapes_recursive(slide.shapes):
                if shape.shape_type != MSO_SHAPE_TYPE.PICTURE:
                    continue
                picture_count += 1
                blob = shape.image.blob
                embedded_hashes.add(_sha256(blob))

                # Verify aspect ratio is preserved (never stretched/distorted!)
                with Image.open(io.BytesIO(blob)) as im:
                    iw, ih = im.size
                img_ar = iw / max(1, ih)
                shape_ar = float(shape.width) / max(1.0, float(shape.height))
                rel_err = abs(shape_ar - img_ar) / max(1e-6, img_ar)
                if rel_err > 0.03:
                    distorted.append(
                        f"Slide {idx}: shape_ar={shape_ar:.3f} vs img_ar={img_ar:.3f} (err={rel_err:.1%})"
                    )

        assert not distorted, f"Distorted/stretched embedded images detected: {distorted}"
        assert picture_count >= 10, f"Expected >=10 embedded pictures (6 figures + 4 screenshots), got {picture_count}"

        # Verify all 6 figures and all 4 screenshots are embedded (by exact blob hash or script reference)
        expected_assets = [FIGURES_DIR / f for f in EXPECTED_FIGURES] + [
            SCREENSHOTS_DIR / s for s in EXPECTED_SCREENSHOTS
        ]
        exact_matches = 0
        missing_by_hash: List[str] = []
        for asset in expected_assets:
            assert asset.exists(), f"Missing expected image asset: {asset}"
            if _sha256(asset.read_bytes()) in embedded_hashes:
                exact_matches += 1
            else:
                missing_by_hash.append(asset.name)

        # If build_slides.py embeds images directly via add_picture(path), all 10 match byte-for-byte.
        # Allow cropped/resized PNG copies ONLY if all 10 unique blobs exist AND build_slides.py loads all 10 paths.
        if missing_by_hash:
            assert len(embedded_hashes) >= 10, (
                f"Missing embedded assets {missing_by_hash} and only {len(embedded_hashes)} unique images in deck"
            )
            build_script = (PROJECT_ROOT / "scripts" / "build_slides.py").read_text(encoding="utf-8")
            for asset in expected_assets:
                assert asset.name in build_script, (
                    f"Asset {asset.name} neither matched byte-for-byte in PPTX nor referenced in scripts/build_slides.py"
                )
        else:
            assert exact_matches == 10

    def test_every_slide_has_vietnamese_speaker_notes_and_zero_placeholders(
        self, prs: Presentation
    ) -> None:
        all_slide_text: List[str] = []
        for idx, slide in enumerate(prs.slides, start=1):
            slide_chunks: List[str] = []
            for shape in _iter_shapes_recursive(slide.shapes):
                texts, _ = _extract_shape_text_and_fonts(shape)
                slide_chunks.extend(texts)
            slide_text = " ".join(slide_chunks)
            all_slide_text.append(slide_text)

            bad_slide = PLACEHOLDER_RE.findall(slide_text)
            assert not bad_slide, f"Placeholder token(s) on Slide {idx}: {bad_slide}"

            assert slide.has_notes_slide, f"Slide {idx} has no speaker notes slide!"
            notes = (slide.notes_slide.notes_text_frame.text or "").strip()
            assert len(notes) >= 80, (
                f"Slide {idx} speaker notes too short ({len(notes)} chars): {notes!r}"
            )
            bad_notes = PLACEHOLDER_RE.findall(notes)
            assert not bad_notes, f"Placeholder token(s) in Slide {idx} speaker notes: {bad_notes}"

        # Verify real measured metrics appear in the deck
        full_deck_text = "\n".join(all_slide_text)
        comp = json.loads((METRICS_DIR / "comparison_summary.json").read_text(encoding="utf-8"))
        for key in PRIMARY_TIERS:
            s = comp["models"][key]["summary"]
            joint_pct = f"{s['joint_micro_f1'] * 100:.2f}"
            ad_pct = f"{s['ad_micro_f1'] * 100:.2f}"
            assert joint_pct in full_deck_text, (
                f"Presentation deck missing measured Joint Micro-F1 {joint_pct}% for {key}"
            )
            assert ad_pct in full_deck_text, (
                f"Presentation deck missing measured AD Micro-F1 {ad_pct}% for {key}"
            )

    def test_slide_previews_rendered_for_every_slide(self, prs: Presentation) -> None:
        assert PREVIEWS_DIR.exists(), f"Missing slide_previews directory: {PREVIEWS_DIR}"
        pngs = sorted(PREVIEWS_DIR.glob("*.png"))
        assert len(pngs) == len(prs.slides), (
            f"Expected {len(prs.slides)} rendered slide previews in {PREVIEWS_DIR}, found {len(pngs)}"
        )
        for p in pngs:
            assert p.stat().st_size > 15_000, f"Slide preview suspiciously small: {p}"
            with Image.open(p) as im:
                assert im.format == "PNG"
                assert im.size[0] >= 960 and im.size[1] >= 540


class TestPresentationGuideAndAcceptanceReport:
    """Verify PRESENTATION_GUIDE.md and ACCEPTANCE_REPORT.md completeness & 100% metric alignment."""

    def test_presentation_guide_complete_and_metric_accurate(self) -> None:
        assert GUIDE_PATH.exists(), f"Missing presentation guide: {GUIDE_PATH}"
        text = GUIDE_PATH.read_text(encoding="utf-8")
        assert len(text) > 3000, f"PRESENTATION_GUIDE.md unexpectedly short ({len(text)} chars)"
        assert not PLACEHOLDER_RE.search(text), "Placeholder found in PRESENTATION_GUIDE.md!"

        comp = json.loads((METRICS_DIR / "comparison_summary.json").read_text(encoding="utf-8"))
        for key in PRIMARY_TIERS:
            joint_pct = f"{comp['models'][key]['summary']['joint_micro_f1'] * 100:.2f}"
            assert joint_pct in text, (
                f"PRESENTATION_GUIDE.md missing measured Joint Micro-F1 {joint_pct}% for {key}"
            )

    def test_acceptance_report_complete_and_matches_all_seven_models(self) -> None:
        assert ACCEPTANCE_PATH.exists(), f"Missing acceptance report: {ACCEPTANCE_PATH}"
        text = ACCEPTANCE_PATH.read_text(encoding="utf-8")
        assert len(text) > 5000, f"ACCEPTANCE_REPORT.md unexpectedly short ({len(text)} chars)"
        assert not PLACEHOLDER_RE.search(text), "Placeholder found in ACCEPTANCE_REPORT.md!"

        comp = json.loads((METRICS_DIR / "comparison_summary.json").read_text(encoding="utf-8"))
        for model_name, mdata in comp["models"].items():
            s: Dict[str, float] = mdata["summary"]
            for metric_key in ("ad_micro_f1", "joint_micro_f1", "exact_match_review_ratio"):
                val = f"{s[metric_key] * 100:.2f}"
                assert val in text, (
                    f"ACCEPTANCE_REPORT.md missing measured {metric_key}={val}% for {model_name}"
                )

        # Ensure acceptance report references all deliverables
        for token in (
            "Vietnamese_ABSA_Presentation.pptx",
            "PRESENTATION_GUIDE.md",
            "REPORT.md",
            "README.md",
            "ui_tab1_comparison.png",
        ):
            assert token in text, f"ACCEPTANCE_REPORT.md missing reference to {token}"
