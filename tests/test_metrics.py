"""Unit tests for ABSA evaluation metrics, artifact I/O, and McNemar's test.

Verifies `src.evaluation.metrics` with hand-calculated exact assertions,
edge cases (all-None reviews, zero predictions, wrong polarity on right aspect),
statistical significance testing, and unified JSON serialization round-trips.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.metrics import (
    ASPECTS,
    compute_absa_metrics,
    format_metrics_summary,
    load_predictions,
    mcnemar_test,
    save_metrics,
    save_predictions,
)


class TestComputeABSAMetricsHandCalculated:
    """Exact hand-calculated metric verification."""

    def test_exact_hand_calculated_small_aspects(self) -> None:
        """Verify AD, Polarity (Gold / E2E / Oracle), Joint ABSA, 4-class, and CM."""
        aspects = ["BATTERY", "CAMERA", "SCREEN"]
        # 4 reviews x 3 aspects; labels: 0=None, 1=Neg, 2=Neu, 3=Pos
        # Review 0: gold [3, 1, 0], pred [3, 1, 0] -> exact review match!
        # Review 1: gold [3, 2, 1], pred [3, 3, 0] -> BAT TP(Pos), CAM wrong pol(2->3), SCR FN(1->0)
        # Review 2: gold [0, 0, 3], pred [1, 0, 3] -> BAT FP(0->1), CAM TN(0->0), SCR TP(Pos)
        # Review 3: gold [0, 0, 0], pred [0, 0, 0] -> all-None exact match!
        y_true = np.array(
            [
                [3, 1, 0],
                [3, 2, 1],
                [0, 0, 3],
                [0, 0, 0],
            ],
            dtype=np.int64,
        )
        y_pred = np.array(
            [
                [3, 1, 0],
                [3, 3, 0],
                [1, 0, 3],
                [0, 0, 0],
            ],
            dtype=np.int64,
        )

        # Construct y_prob so that for (1, 2) where gold=1 and hard pred=0 (missed aspect),
        # oracle argmax over {1,2,3} picks class 1 (Negative), while for (1, 1) gold=2
        # oracle still picks class 3 (Positive).
        y_prob = np.full((4, 3, 4), 0.05, dtype=np.float64)
        for i in range(4):
            for a in range(3):
                y_prob[i, a, y_pred[i, a]] = 0.85
        # At (1, 2): hard pred is 0 (0.60), but among {1,2,3}, class 1 has highest prob (0.30)
        y_prob[1, 2] = [0.60, 0.30, 0.05, 0.05]

        res = compute_absa_metrics(y_true, y_pred, aspects=aspects, y_prob=y_prob)

        # ---- 1. Aspect Detection (binary y > 0) ----
        # Total cells = 12.
        # BATTERY: gold=[1,1,0,0], pred=[1,1,1,0] -> TP=2, FP=1, FN=0, TN=1 -> P=2/3, R=1, F1=4/5=0.8
        # CAMERA:  gold=[1,1,0,0], pred=[1,1,0,0] -> TP=2, FP=0, FN=0, TN=2 -> P=1, R=1, F1=1.0
        # SCREEN:  gold=[0,1,1,0], pred=[0,0,1,0] -> TP=1, FP=0, FN=1, TN=2 -> P=1, R=1/2, F1=2/3
        # Overall AD: TP=5, FP=1, FN=1, TN=5 -> P=5/6, R=5/6, Micro-F1=5/6, Acc=10/12=5/6
        ad = res["aspect_detection"]
        assert ad["tp"] == 5
        assert ad["fp"] == 1
        assert ad["fn"] == 1
        assert ad["tn"] == 5
        assert ad["precision"] == pytest.approx(5 / 6, abs=1e-12)
        assert ad["recall"] == pytest.approx(5 / 6, abs=1e-12)
        assert ad["micro_f1"] == pytest.approx(5 / 6, abs=1e-12)
        assert ad["accuracy"] == pytest.approx(10 / 12, abs=1e-12)
        assert ad["macro_f1"] == pytest.approx((0.8 + 1.0 + 2 / 3) / 3, abs=1e-12)
        assert ad["per_aspect"]["BATTERY"]["f1"] == pytest.approx(0.8, abs=1e-12)
        assert ad["per_aspect"]["CAMERA"]["f1"] == pytest.approx(1.0, abs=1e-12)
        assert ad["per_aspect"]["SCREEN"]["f1"] == pytest.approx(2 / 3, abs=1e-12)

        # ---- 2. Polarity (given gold active: 6 cells) ----
        # Gold active pairs (yt, yp):
        # (0,0):(3,3), (0,1):(1,1), (1,0):(3,3), (1,1):(2,3), (1,2):(1,0), (2,2):(3,3)
        # Class 1 (Neg): yt=[1,1], yp=[1,0] -> TP=1, FP=0, FN=1 -> P=1, R=1/2, F1=2/3
        # Class 2 (Neu): yt=[2],   yp=[3]   -> TP=0, FP=0, FN=1 -> P=0, R=0,   F1=0.0
        # Class 3 (Pos): yt=[3,3,3], yp=[3,3,3] + FP at (1,1) -> TP=3, FP=1, FN=0 -> P=3/4, R=1, F1=6/7
        # Macro-F1 = (2/3 + 0 + 6/7) / 3 = (14 + 18) / 63 = 32/63
        # Micro (sum_tp=4, sum_fp=1, sum_fn=2): P=4/5, R=4/6=2/3, F1=8/11
        # Accuracy = 4/6 = 2/3, missed_gold_aspects = 1, coverage = 5/6
        pol = res["polarity"]
        assert pol["support"] == 6
        assert pol["accuracy"] == pytest.approx(4 / 6, abs=1e-12)
        assert pol["macro_f1"] == pytest.approx((2 / 3 + 0.0 + 6 / 7) / 3, abs=1e-12)
        assert pol["micro_f1"] == pytest.approx(8 / 11, abs=1e-12)
        assert pol["given_gold_aspect"]["missed_gold_aspects"] == 1
        assert pol["given_gold_aspect"]["coverage"] == pytest.approx(5 / 6, abs=1e-12)

        # End-to-end polarity (intersection where yt>0 & yp>0: 5 cells)
        # Pairs: (3,3), (1,1), (3,3), (2,3), (3,3)
        # Neg: TP=1,FP=0,FN=0 -> F1=1.0
        # Neu: TP=0,FP=0,FN=1 -> F1=0.0
        # Pos: TP=3,FP=1,FN=0 -> F1=6/7
        # Macro-F1 = (1 + 0 + 6/7)/3 = 13/21; Acc = 4/5 = 0.8
        e2e = pol["end_to_end_polarity"]
        assert e2e["support"] == 5
        assert e2e["accuracy"] == pytest.approx(4 / 5, abs=1e-12)
        assert e2e["macro_f1"] == pytest.approx((1.0 + 0.0 + 6 / 7) / 3, abs=1e-12)

        # Oracle polarity from y_prob on gold active (6 cells):
        # Pairs: (3,3), (1,1), (3,3), (2,3), (1,1), (3,3)
        # Neg: TP=2,FP=0,FN=0 -> F1=1.0
        # Neu: TP=0,FP=0,FN=1 -> F1=0.0
        # Pos: TP=3,FP=1,FN=0 -> F1=6/7
        # Macro-F1 = (1 + 0 + 6/7)/3 = 13/21; Acc = 5/6
        oracle = pol["oracle_given_gold_from_prob"]
        assert oracle["support"] == 6
        assert oracle["accuracy"] == pytest.approx(5 / 6, abs=1e-12)
        assert oracle["macro_f1"] == pytest.approx((1.0 + 0.0 + 6 / 7) / 3, abs=1e-12)

        # ---- 3. Joint ABSA exact tuples (sample, aspect, polarity) ----
        # Gold tuples = 6, Pred tuples = 6.
        # Exact TP tuples: (0,BAT,3), (0,CAM,1), (1,BAT,3), (2,SCR,3) -> TP=4
        # FP tuples (yp>0 & yt!=yp): (1,CAM,3), (2,BAT,1) -> FP=2
        # FN tuples (yt>0 & yt!=yp): (1,CAM,2), (1,SCR,1) -> FN=2
        # Joint Micro: P=4/6=2/3, R=4/6=2/3, F1=2/3
        # Per-aspect Joint:
        #   BATTERY: TP=2, FP=1, FN=0 -> F1=4/5=0.8
        #   CAMERA:  TP=1, FP=1, FN=1 -> F1=1/2=0.5
        #   SCREEN:  TP=1, FP=0, FN=1 -> F1=2/3
        # Joint Macro-F1 = (0.8 + 0.5 + 2/3) / 3
        # Exact match reviews: Review 0 and Review 3 -> 2/4 = 0.5
        joint = res["joint_absa"]
        assert joint["tp"] == 4
        assert joint["fp"] == 2
        assert joint["fn"] == 2
        assert joint["gold_tuples"] == 6
        assert joint["pred_tuples"] == 6
        assert joint["precision"] == pytest.approx(2 / 3, abs=1e-12)
        assert joint["recall"] == pytest.approx(2 / 3, abs=1e-12)
        assert joint["micro_f1"] == pytest.approx(2 / 3, abs=1e-12)
        assert joint["macro_f1"] == pytest.approx((0.8 + 0.5 + 2 / 3) / 3, abs=1e-12)
        assert joint["exact_match_review_ratio"] == pytest.approx(0.5, abs=1e-12)

        assert res["per_aspect_joint"]["BATTERY"]["f1"] == pytest.approx(0.8, abs=1e-12)
        assert res["per_aspect_joint"]["CAMERA"]["f1"] == pytest.approx(0.5, abs=1e-12)
        assert res["per_aspect_joint"]["SCREEN"]["f1"] == pytest.approx(2 / 3, abs=1e-12)

        # ---- 4. 4x4 Confusion Matrix ----
        expected_cm = [
            [5, 1, 0, 0],  # Gold None: 5->0, 1->1
            [1, 1, 0, 0],  # Gold Neg:  1->0, 1->1
            [0, 0, 0, 1],  # Gold Neu:  1->3
            [0, 0, 0, 3],  # Gold Pos:  3->3
        ]
        assert res["confusion_matrix_4class"] == expected_cm
        assert sum(sum(row) for row in res["confusion_matrix_4class"]) == 12

    def test_wrong_polarity_is_ad_tp_but_joint_fp_and_fn(self) -> None:
        """Detecting the right aspect with wrong polarity: AD F1=1.0, Joint F1=0.0."""
        y_true = np.zeros((1, len(ASPECTS)), dtype=np.int64)
        y_pred = np.zeros((1, len(ASPECTS)), dtype=np.int64)
        y_true[0, 0] = 3  # BATTERY#Positive
        y_pred[0, 0] = 1  # BATTERY#Negative

        res = compute_absa_metrics(y_true, y_pred)
        assert res["aspect_detection"]["micro_f1"] == pytest.approx(1.0)
        assert res["aspect_detection"]["tp"] == 1
        assert res["joint_absa"]["tp"] == 0
        assert res["joint_absa"]["fp"] == 1
        assert res["joint_absa"]["fn"] == 1
        assert res["joint_absa"]["micro_f1"] == pytest.approx(0.0)
        assert res["polarity"]["accuracy"] == pytest.approx(0.0)
        assert res["joint_absa"]["exact_match_review_ratio"] == pytest.approx(0.0)

    def test_perfect_predictions_10_aspects(self) -> None:
        """Perfect predictions covering all 10 aspects and all 3 polarities yield F1 = 1.0."""
        y = np.zeros((3, len(ASPECTS)), dtype=np.int64)
        for a in range(len(ASPECTS)):
            y[a % 3, a] = (a % 3) + 1
        res = compute_absa_metrics(y, y.copy())
        assert res["aspect_detection"]["micro_f1"] == pytest.approx(1.0)
        assert res["aspect_detection"]["macro_f1"] == pytest.approx(1.0)
        assert res["polarity"]["macro_f1"] == pytest.approx(1.0)
        assert res["polarity"]["accuracy"] == pytest.approx(1.0)
        assert res["joint_absa"]["micro_f1"] == pytest.approx(1.0)
        assert res["joint_absa"]["macro_f1"] == pytest.approx(1.0)
        assert res["joint_absa"]["exact_match_review_ratio"] == pytest.approx(1.0)


class TestComputeABSAMetricsEdgeCases:
    """Edge cases and input validation."""

    def test_all_none_reviews(self) -> None:
        """All-None gold and predictions must not divide by zero."""
        y_true = np.zeros((5, len(ASPECTS)), dtype=np.int64)
        y_pred = np.zeros((5, len(ASPECTS)), dtype=np.int64)
        res = compute_absa_metrics(y_true, y_pred)
        assert res["aspect_detection"]["micro_f1"] == 0.0
        assert res["aspect_detection"]["macro_f1"] == 0.0
        assert res["aspect_detection"]["accuracy"] == pytest.approx(1.0)
        assert res["polarity"]["support"] == 0
        assert res["polarity"]["macro_f1"] == 0.0
        assert res["joint_absa"]["micro_f1"] == 0.0
        assert res["joint_absa"]["exact_match_review_ratio"] == pytest.approx(1.0)

    def test_zero_predictions_on_active_gold(self) -> None:
        """Predicting all zeros when gold has active labels produces 0 F1 and full FN."""
        y_true = np.zeros((2, len(ASPECTS)), dtype=np.int64)
        y_true[0, 0] = 3
        y_true[1, 1] = 1
        y_pred = np.zeros_like(y_true)
        res = compute_absa_metrics(y_true, y_pred)
        assert res["aspect_detection"]["micro_f1"] == 0.0
        assert res["aspect_detection"]["fn"] == 2
        assert res["polarity"]["support"] == 2
        assert res["polarity"]["given_gold_aspect"]["missed_gold_aspects"] == 2
        assert res["polarity"]["given_gold_aspect"]["coverage"] == 0.0
        assert res["polarity"]["end_to_end_polarity"]["support"] == 0
        assert res["joint_absa"]["micro_f1"] == 0.0
        assert res["joint_absa"]["fn"] == 2
        assert res["joint_absa"]["exact_match_review_ratio"] == 0.0

    def test_empty_batch(self) -> None:
        """Empty (0, 10) inputs return clean zeroed metrics."""
        y_empty = np.zeros((0, len(ASPECTS)), dtype=np.int64)
        res = compute_absa_metrics(y_empty, y_empty)
        assert res["num_samples"] == 0
        assert res["joint_absa"]["micro_f1"] == 0.0
        assert res["joint_absa"]["exact_match_review_ratio"] == 0.0

    def test_invalid_inputs_raise_value_error(self) -> None:
        """Shape mismatches, invalid label IDs, and bad y_prob shapes raise ValueError."""
        valid = np.zeros((2, len(ASPECTS)), dtype=np.int64)
        with pytest.raises(ValueError):
            compute_absa_metrics(np.zeros((2, 5), dtype=np.int64), valid)
        with pytest.raises(ValueError):
            bad_label = valid.copy()
            bad_label[0, 0] = 4
            compute_absa_metrics(bad_label, valid)
        with pytest.raises(ValueError):
            bad_neg = valid.copy()
            bad_neg[0, 0] = -1
            compute_absa_metrics(valid, bad_neg)
        with pytest.raises(ValueError):
            compute_absa_metrics(valid, valid, y_prob=np.zeros((2, len(ASPECTS), 3)))


class TestMcNemarStatisticalTest:
    """Exact verification of paired McNemar's significance test."""

    def test_identical_models_tie(self) -> None:
        yt = np.array([[3, 0, 1], [0, 2, 0]])
        yp = np.array([[3, 0, 0], [0, 2, 1]])
        res = mcnemar_test(yt, yp, yp)
        assert res["n10"] == 0
        assert res["n01"] == 0
        assert res["discordant"] == 0
        assert res["p_value"] == pytest.approx(1.0)
        assert res["better_model"] == "tie"
        assert res["significant_05"] is False

    def test_small_discordant_exact_binomial(self) -> None:
        """10 cells where only B is right, 0 where only A is right -> exact p = 2/1024."""
        yt = np.ones((10, 2), dtype=np.int64)
        ya = np.ones((10, 2), dtype=np.int64)
        yb = np.ones((10, 2), dtype=np.int64)
        # Make A wrong on column 0 for all 10 rows -> n11=10, n10=0, n01=10, n00=0
        ya[:, 0] = 0
        res = mcnemar_test(yt, ya, yb, level="cell")
        expected_p = 2.0 * (0.5 ** 10)
        assert res["n11"] == 10
        assert res["n10"] == 0
        assert res["n01"] == 10
        assert res["n00"] == 0
        assert res["method"] == "exact_binomial"
        assert res["exact_p_value"] == pytest.approx(expected_p, abs=1e-12)
        assert res["p_value"] == pytest.approx(expected_p, abs=1e-12)
        assert res["significant_05"] is True
        assert res["significant_01"] is True
        assert res["better_model"] == "model_b"

    def test_large_discordant_chi2_continuity_corrected(self) -> None:
        """n01=30, n10=10 (discordant=40 >= 25) -> chi2 = (20-1)^2 / 40 = 9.025."""
        yt = np.ones((50, 1), dtype=np.int64)
        ya = np.ones((50, 1), dtype=np.int64)
        yb = np.ones((50, 1), dtype=np.int64)
        ya[:30, 0] = 2  # A wrong, B right -> n01 = 30
        yb[30:40, 0] = 2  # A right, B wrong -> n10 = 10
        # rows 40..49 both right -> n11 = 10
        res = mcnemar_test(yt, ya, yb, level="cell")
        expected_stat = ((30 - 10 - 1) ** 2) / 40.0
        expected_p = math.erfc(math.sqrt(expected_stat / 2.0))
        assert res["n11"] == 10
        assert res["n10"] == 10
        assert res["n01"] == 30
        assert res["n00"] == 0
        assert res["method"] == "chi2_continuity_corrected"
        assert res["statistic"] == pytest.approx(expected_stat, abs=1e-12)
        assert res["chi2_p_value"] == pytest.approx(expected_p, abs=1e-12)
        assert res["p_value"] == pytest.approx(expected_p, abs=1e-12)
        assert res["significant_01"] is True
        assert res["better_model"] == "model_b"

    def test_review_level_and_active_only(self) -> None:
        yt = np.array([[3, 0, 0], [0, 1, 0], [0, 0, 0]])
        ya = np.array([[3, 0, 0], [0, 2, 0], [0, 0, 0]])
        yb = np.array([[3, 0, 0], [0, 1, 0], [0, 0, 0]])
        res_rev = mcnemar_test(yt, ya, yb, level="review")
        assert res_rev["level"] == "review"
        assert res_rev["n11"] == 2
        assert res_rev["n01"] == 1
        assert res_rev["n10"] == 0

        res_act = mcnemar_test(yt, ya, yb, level="cell", active_only=True)
        assert res_act["level"] == "active_cell"
        # Active cells are only (0,0) and (1,1)
        assert res_act["n_items"] == 2
        assert res_act["n11"] == 1
        assert res_act["n01"] == 1


class TestPredictionAndMetricsIO:
    """Unified JSON artifact save/load tests with UTF-8 Vietnamese strings."""

    def test_save_and_load_predictions_roundtrip(self, tmp_path: Path) -> None:
        ids = [101, 102]
        y_true = np.zeros((2, len(ASPECTS)), dtype=np.int64)
        y_true[0, 0] = 3
        y_true[1, 1] = 1
        y_pred = y_true.copy()
        y_prob = np.full((2, len(ASPECTS), 4), 0.25, dtype=np.float64)

        out = save_predictions(
            model_name="unit_test_model",
            split="dev",
            ids=ids,
            y_true=y_true,
            y_pred=y_pred,
            y_prob=y_prob,
            inference_time_ms_per_sample=1.234,
            extra={"note": "Kiểm thử tiếng Việt có dấu"},
            output_dir=tmp_path,
        )
        assert out.exists()
        assert out.name == "unit_test_model_dev.json"

        loaded = load_predictions(out)
        assert loaded["model_name"] == "unit_test_model"
        assert loaded["split"] == "dev"
        assert loaded["ids"] == [101, 102]
        assert loaded["y_true"] == y_true.tolist()
        assert loaded["y_pred"] == y_pred.tolist()
        assert np.asarray(loaded["y_prob"]).shape == (2, len(ASPECTS), 4)
        assert loaded["inference_time_ms_per_sample"] == pytest.approx(1.234)
        assert loaded["extra"]["note"] == "Kiểm thử tiếng Việt có dấu"

        metrics = compute_absa_metrics(y_true, y_pred, y_prob=y_prob)
        m_path = save_metrics(
            model_name="unit_test_model",
            split="dev",
            metrics=metrics,
            extra={"desc": "Tốt"},
            output_dir=tmp_path,
        )
        assert m_path.exists()
        saved_m = json.loads(m_path.read_text(encoding="utf-8"))
        assert saved_m["metrics"]["joint_absa"]["micro_f1"] == pytest.approx(1.0)

        summary_str = format_metrics_summary(metrics, model_name="unit_test_model")
        assert "[unit_test_model]" in summary_str
        assert "Joint Micro/Macro F1=" in summary_str
