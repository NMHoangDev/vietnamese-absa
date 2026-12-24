"""End-to-end 3-tier inference, interpretability, and final artifact/report consistency tests.

Exercises `UnifiedABSAPredictor` across Tier 1 (Classical SVM), Tier 2 (BiLSTM + Attention),
and Tier 3 (PhoBERT Multi-Task) on challenging Vietnamese smartphone reviews, and verifies
that `outputs/metrics/`, `outputs/figures/`, `REPORT.md`, and `README.md` reflect authentic
measured numbers without placeholders.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict

import pytest

from src.config import ASPECTS, FIGURES_DIR, METRICS_DIR, NUM_ASPECTS, PROJECT_ROOT
from src.inference.predictor import UnifiedABSAPredictor

PRIMARY_TIERS = ["classical_svm", "bilstm_attention", "phobert_multitask"]
CONTRAST_REVIEW = "Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ"
TEENCODE_NEGATION_REVIEW = (
    "Đt xài ko mượt, pin tụt nhanh lắm nhưng nv tgdd tư vấn rất nhiệt tình 👍"
)
POSITIVE_MULTI_REVIEW = "Thiết kế đẹp, chơi game mượt, giá cả hợp lý, rất đáng mua"


@pytest.fixture(scope="module")
def predictor() -> UnifiedABSAPredictor:
    """Module-scoped CPU predictor shared across E2E tests."""
    return UnifiedABSAPredictor(device="cpu", lazy=True)


class TestUnifiedABSAPredictorE2E:
    """Live 3-tier E2E inference & interpretability verification."""

    def test_all_three_primary_tiers_available(self, predictor: UnifiedABSAPredictor) -> None:
        avail = predictor.available_models()
        for key in PRIMARY_TIERS:
            assert key in avail
            assert avail[key]["exists"] is True, f"Checkpoint missing or incomplete for {key}: {avail[key]['error']}"

    def test_contrasting_review_three_tiers_and_explanations(
        self, predictor: UnifiedABSAPredictor
    ) -> None:
        res = predictor.predict_all(CONTRAST_REVIEW, model_keys=PRIMARY_TIERS)

        # 1. Preprocessing trace verification
        prep = res["preprocessing"]
        assert prep["raw"] == CONTRAST_REVIEW
        assert "nhưng" in prep["detected_contrast_markers"]
        assert len(prep["tokens"]) >= 4

        # 2. All 3 tiers load and execute cleanly
        assert set(PRIMARY_TIERS).issubset(set(res["available_model_keys"]))
        for key in PRIMARY_TIERS:
            m_res = res["models"][key]
            assert m_res["status"] == "ok", f"Model {key} failed: {m_res['error']}"
            assert m_res["error"] is None
            assert m_res["latency_ms"] >= 0.0
            assert len(m_res["label_vector"]) == NUM_ASPECTS
            assert all(v in (0, 1, 2, 3) for v in m_res["label_vector"])

            preds = m_res["predictions"]
            assert set(preds.keys()) == set(ASPECTS)
            for asp in ASPECTS:
                p = preds[asp]
                assert p["label"] in ("None", "Negative", "Neutral", "Positive")
                assert len(p["probs"]) == 4
                assert sum(p["probs"]) == pytest.approx(1.0, abs=1e-3)
                assert p["confidence"] == pytest.approx(p["probs"][p["label_id"]], abs=1e-3)

            # Every tier MUST detect BATTERY=Positive, SCREEN=Positive, and active CAMERA (not Positive)
            assert preds["BATTERY"]["label"] == "Positive", (
                f"{key} expected BATTERY=Positive, got {preds['BATTERY']}"
            )
            assert preds["SCREEN"]["label"] == "Positive", (
                f"{key} expected SCREEN=Positive, got {preds['SCREEN']}"
            )
            assert preds["CAMERA"]["label"] in ("Negative", "Neutral"), (
                f"{key} expected CAMERA active Negative/Neutral, got {preds['CAMERA']}"
            )

            # Verify interpretability payload per tier
            interp = m_res["interpretability"]
            if key == "classical_svm":
                assert interp["type"] == "tfidf_features"
                assert len(interp["top_features"].get("BATTERY", [])) > 0
                assert len(interp["top_features"].get("CAMERA", [])) > 0
            else:
                assert interp["type"] == "token_attention"
                assert interp["has_learned_attention"] is True
                toks = interp["tokens"]
                assert len(toks) >= 4
                for asp in ("BATTERY", "CAMERA", "SCREEN"):
                    w = interp["attention_weights"][asp]
                    assert len(w) == len(toks)
                    assert all(x >= 0.0 for x in w)
                    assert sum(w) == pytest.approx(1.0, abs=1e-3)

        # Both aspect-attention neural tiers (BiLSTM + PhoBERT) MUST resolve the 'nhưng' contrast:
        # BATTERY=Positive, SCREEN=Positive, CAMERA=Negative
        for neural_key in ("bilstm_attention", "phobert_multitask"):
            n_preds = res["models"][neural_key]["predictions"]
            assert n_preds["CAMERA"]["label"] == "Negative", (
                f"{neural_key} expected CAMERA=Negative on contrasting clause, got {n_preds['CAMERA']}"
            )

    def test_teencode_negation_and_positive_reviews(
        self, predictor: UnifiedABSAPredictor
    ) -> None:
        res_tc = predictor.predict_all(TEENCODE_NEGATION_REVIEW, model_keys=PRIMARY_TIERS)
        prep = res_tc["preprocessing"]
        assert "không" in prep["normalized"]
        assert "nhân viên" in prep["normalized"]
        assert "thế giới di động" in prep["normalized"]
        assert "emoji_pos" in prep["normalized"]
        assert "nhưng" in prep["detected_contrast_markers"]
        assert "không" in prep["detected_negation_markers"]
        assert len(prep["detected_teencode"]) >= 3

        for key in PRIMARY_TIERS:
            m_res = res_tc["models"][key]
            assert m_res["status"] == "ok", f"{key} failed on teencode review: {m_res['error']}"
            labels = {a["label"] for a in m_res["active_aspects"]}
            assert "Positive" in labels and "Negative" in labels, (
                f"{key} failed to detect mixed Positive+Negative on contrasting teencode review: "
                f"{m_res['active_aspects']}"
            )

        res_pos = predictor.predict_all(POSITIVE_MULTI_REVIEW, model_keys=PRIMARY_TIERS)
        for key in PRIMARY_TIERS:
            m_res = res_pos["models"][key]
            assert m_res["status"] == "ok"
            pos_aspects = [a["aspect"] for a in m_res["active_aspects"] if a["label"] == "Positive"]
            assert len(pos_aspects) >= 2, f"{key} detected too few Positive aspects: {m_res['active_aspects']}"

    def test_empty_input_graceful_handling(self, predictor: UnifiedABSAPredictor) -> None:
        res = predictor.predict_all("   ", model_keys=PRIMARY_TIERS)
        assert res["available_model_keys"] == []
        for key in PRIMARY_TIERS:
            assert res["models"][key]["status"] == "unavailable"


class TestEvaluationArtifactsAndReportIntegrity:
    """Verify evaluation outputs, academic figures, and real measured metrics in REPORT.md & README.md."""

    def test_comparison_summary_and_error_analysis_jsons(self) -> None:
        comp_path = METRICS_DIR / "comparison_summary.json"
        err_path = METRICS_DIR / "error_analysis.json"
        assert comp_path.exists(), f"Missing {comp_path}"
        assert err_path.exists(), f"Missing {err_path}"

        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        assert comp["split"] == "test"
        for key in PRIMARY_TIERS:
            assert key in comp["models"], f"{key} missing from comparison_summary.json"
        assert len(comp["leaderboard"]) >= 3
        assert len(comp.get("significance_tests_mcnemar", {})) >= 1

        err = json.loads(err_path.read_text(encoding="utf-8"))
        assert err["num_test_samples"] == 2224
        for key in PRIMARY_TIERS:
            assert key in err["models"], f"{key} missing from error_analysis.json"
        assert len(err.get("slice_metrics", {})) >= 5
        assert len(err.get("error_taxonomy", {})) >= 3

    def test_all_six_academic_figures_exist_and_nonempty(self) -> None:
        expected_figs = [
            "eda_aspect_polarity_dist.png",
            "model_comparison_bar.png",
            "per_aspect_f1_heatmap.png",
            "ablation_study.png",
            "linguistic_error_slices.png",
            "confusion_matrix_best.png",
        ]
        for fname in expected_figs:
            fpath = FIGURES_DIR / fname
            assert fpath.exists(), f"Missing generated figure: {fpath}"
            assert fpath.stat().st_size > 10_000, f"Figure too small / corrupted: {fpath}"

    def test_report_and_readme_match_real_measured_metrics(self) -> None:
        comp = json.loads((METRICS_DIR / "comparison_summary.json").read_text(encoding="utf-8"))
        report_path = PROJECT_ROOT / "REPORT.md"
        readme_path = PROJECT_ROOT / "README.md"
        assert report_path.exists(), "Missing REPORT.md"
        assert readme_path.exists(), "Missing README.md"

        report_text = report_path.read_text(encoding="utf-8")
        readme_text = readme_path.read_text(encoding="utf-8")
        assert len(report_text) > 5000, "REPORT.md appears unexpectedly short"
        assert len(readme_text) > 1500, "README.md appears unexpectedly short"

        # Ensure zero leftover placeholder strings
        placeholder_re = re.compile(r"\b(?:TBD|XX\.XX|PLACEHOLDER)\b|\[insert", re.IGNORECASE)
        assert not placeholder_re.search(report_text), "Placeholder token found in REPORT.md!"
        assert not placeholder_re.search(readme_text), "Placeholder token found in README.md!"

        # Verify each primary tier's exact measured test Joint Micro-F1 and AD Micro-F1 appear in REPORT.md
        # and Joint Micro-F1 appears in README.md
        for key in PRIMARY_TIERS:
            summary: Dict[str, float] = comp["models"][key]["summary"]
            joint_pct = f"{summary['joint_micro_f1'] * 100:.2f}"
            ad_pct = f"{summary['ad_micro_f1'] * 100:.2f}"
            assert joint_pct in report_text, (
                f"REPORT.md missing measured test Joint Micro-F1 {joint_pct}% for {key}"
            )
            assert ad_pct in report_text, (
                f"REPORT.md missing measured test AD Micro-F1 {ad_pct}% for {key}"
            )
            assert joint_pct in readme_text, (
                f"README.md missing measured test Joint Micro-F1 {joint_pct}% for {key}"
            )
