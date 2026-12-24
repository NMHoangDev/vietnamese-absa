"""Model architecture, checkpoint, attention normalization, ViT5 round-trip & prediction JSON tests.

Verifies all 3 ABSA tiers:
- Tier 1 Classical (`classical_svm`, `classical_logreg`, `classical_svm_direct4`)
- Tier 2 Deep Sequence (`bilstm_attention`, `bilstm_maxpool`)
- Tier 3 Vietnamese Transformer (`phobert_multitask`, optional `phobert_vanilla`, `ViT5` serializer/parser)

All model tests run cleanly on CPU (`device="cpu"`) so they are deterministic and GPU-safe.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import pytest
import torch

from src.config import ASPECTS, METRICS_DIR, MODELS_DIR, NUM_ASPECTS, PREDICTIONS_DIR
from src.evaluation.metrics import compute_absa_metrics, load_predictions
from src.models.bilstm.model import AspectAwareBiLSTMAttention, BiLSTMMaxPool, load_checkpoint as load_bilstm
from src.models.bilstm.vocab import CharVocab, PAD_IDX, WordVocab
from src.models.classical.model import ClassicalABSAModel
from src.models.transformer.model import (
    AspectAttentionPooling,
    PhoBERTMultiTaskABSA,
    load_checkpoint as load_phobert,
    merge_subword_attention,
)
from src.models.transformer.seq2seq_vit5 import (
    format_seq2seq_input,
    parse_seq2seq_output,
    serialize_labels,
)


CONTRAST_REVIEW = "Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ"
CONTRAST_SEGMENTED = "Pin trâu , màn đẹp nhưng camera chụp đêm quá tệ"


def _assert_prediction_json_valid(
    pred_path: Path,
    expected_split: str,
    expected_rows: int,
    require_probs: bool = True,
    metrics_path: Path | None = None,
) -> Dict[str, Any]:
    """Validate prediction JSON schema, shapes, label ranges, probability simplex, and metric match."""
    assert pred_path.exists(), f"Missing prediction JSON: {pred_path}"
    data = load_predictions(pred_path)
    assert data["split"] == expected_split
    assert isinstance(data["model_name"], str) and len(data["model_name"]) > 0
    assert isinstance(data["ids"], list) and len(data["ids"]) == expected_rows
    assert isinstance(data.get("inference_time_ms_per_sample"), (int, float))
    assert data["inference_time_ms_per_sample"] >= 0.0

    y_true = np.asarray(data["y_true"], dtype=np.int64)
    y_pred = np.asarray(data["y_pred"], dtype=np.int64)
    assert y_true.shape == (expected_rows, NUM_ASPECTS)
    assert y_pred.shape == (expected_rows, NUM_ASPECTS)
    assert y_true.min() >= 0 and y_true.max() <= 3
    assert y_pred.min() >= 0 and y_pred.max() <= 3
    # Ensure model is not trivially predicting all zeros
    assert int((y_pred > 0).sum()) > 0, f"{pred_path.name} predicted all zeros!"

    y_prob = data.get("y_prob")
    if require_probs:
        assert y_prob is not None, f"Expected y_prob in {pred_path.name}"
    if y_prob is not None:
        probs = np.asarray(y_prob, dtype=np.float64)
        assert probs.shape == (expected_rows, NUM_ASPECTS, 4)
        assert np.all(np.isfinite(probs))
        assert probs.min() >= -1e-6 and probs.max() <= 1.0 + 1e-6
        row_sums = probs.sum(axis=-1)
        assert np.allclose(row_sums, 1.0, atol=1e-3), (
            f"y_prob rows in {pred_path.name} do not sum to 1.0 "
            f"(min={row_sums.min()}, max={row_sums.max()})"
        )

    if metrics_path is not None and metrics_path.exists():
        saved = json.loads(metrics_path.read_text(encoding="utf-8"))
        saved_m = saved.get("metrics", saved)
        recomputed = compute_absa_metrics(y_true, y_pred, y_prob=y_prob)
        for key in ("ad_micro_f1", "ad_macro_f1", "polarity_macro_f1", "joint_micro_f1", "joint_macro_f1"):
            assert recomputed["summary"][key] == pytest.approx(
                saved_m["summary"][key], abs=1e-5
            ), f"Metric mismatch for {pred_path.name} key={key}"

    return data


# ===========================================================================
# Unit Tests: Pure Architecture & Mathematical Invariants (No Checkpoints Needed)
# ===========================================================================


class TestUnitBiLSTMAttentionNormalization:
    """Verify BiLSTM aspect-specific attention strictly sums to 1.0 over non-pad tokens."""

    def test_attention_weights_sum_to_one_and_zero_on_padding(self) -> None:
        torch.manual_seed(42)
        texts = [
            "pin trâu màn_hình đẹp nhưng camera chụp đêm quá tệ",
            "điện_thoại tốt",
            "nhân_viên tư_vấn nhiệt_tình giá hợp_lý pin ổn",
        ]
        w_vocab = WordVocab(min_freq=1).build(texts)
        c_vocab = CharVocab(min_freq=1).build(texts)

        model = AspectAwareBiLSTMAttention(
            vocab_size=len(w_vocab),
            embed_dim=32,
            char_vocab_size=len(c_vocab),
            use_char_cnn=True,
            char_embed_dim=8,
            char_kernel_sizes=(2, 3),
            char_num_filters=8,
            hidden_dim=24,
            num_layers=2,
            num_heads=4,
            attn_dim=16,
            head_hidden_dim=16,
            num_ms_dropout=2,
        )
        model.attach_vocabs(w_vocab, c_vocab)
        model.eval()

        word_ids, mask, char_ids, _ = model._encode_batch_texts(texts, torch.device("cpu"))
        # Batch has varying lengths so padding MUST exist
        assert not bool(mask.all()), "Expected padded tokens in batch"

        with torch.no_grad():
            out = model(word_ids=word_ids, mask=mask, char_ids=char_ids)

        attn = out["attention_weights"]
        assert attn is not None
        assert attn.shape == (len(texts), NUM_ASPECTS, word_ids.shape[1])
        assert torch.isfinite(attn).all()
        assert (attn >= 0.0).all()

        # Pad positions must have strictly 0.0 attention weight
        pad_mask = (~mask).unsqueeze(1).expand_as(attn)
        assert float(attn[pad_mask].abs().max().item()) == 0.0

        # Non-pad positions must sum to 1.0 per sample & aspect
        valid_sums = (attn * mask.unsqueeze(1).float()).sum(dim=-1)
        assert torch.allclose(valid_sums, torch.ones_like(valid_sums), atol=1e-5)

        # Also test explain() output normalization
        exp = model.explain(CONTRAST_SEGMENTED)
        assert exp["has_learned_attention"] is True
        assert len(exp["tokens"]) > 0
        for asp in ASPECTS:
            w = exp["attention_weights"][asp]
            assert len(w) == len(exp["tokens"])
            assert sum(w) == pytest.approx(1.0, abs=1e-5)

    def test_bilstm_maxpool_ablation_forward(self) -> None:
        torch.manual_seed(42)
        w_vocab = WordVocab(min_freq=1).build([CONTRAST_SEGMENTED])
        model = BiLSTMMaxPool(
            vocab_size=len(w_vocab),
            embed_dim=16,
            use_char_cnn=False,
            hidden_dim=16,
            num_layers=1,
            head_hidden_dim=16,
            num_ms_dropout=2,
        )
        model.attach_vocabs(w_vocab, None)
        model.eval()
        y_pred, y_prob = model.predict([CONTRAST_SEGMENTED])
        assert y_pred.shape == (1, NUM_ASPECTS)
        assert y_prob.shape == (1, NUM_ASPECTS, 4)
        assert np.allclose(y_prob.sum(axis=-1), 1.0, atol=1e-5)


class TestUnitPhoBERTAttentionNormalization:
    """Verify PhoBERT AspectAttentionPooling & subword merge attention invariants."""

    def test_aspect_attention_pooling_strict_normalization(self) -> None:
        torch.manual_seed(42)
        pool = AspectAttentionPooling(hidden_size=32, num_aspects=NUM_ASPECTS, dropout=0.0)
        pool.eval()

        seq = torch.randn(3, 12, 32)
        mask = torch.tensor(
            [
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=torch.long,
        )

        with torch.no_grad():
            ctx, attn = pool(seq, mask)

        assert ctx.shape == (3, NUM_ASPECTS, 32)
        assert attn.shape == (3, NUM_ASPECTS, 12)
        assert torch.isfinite(attn).all()
        assert (attn >= 0.0).all()

        pad_mask = (mask == 0).unsqueeze(1).expand_as(attn)
        assert float(attn[pad_mask].abs().max().item()) == 0.0

        valid_sums = (attn * mask.unsqueeze(1).float()).sum(dim=-1)
        assert torch.allclose(valid_sums, torch.ones_like(valid_sums), atol=1e-5)

    def test_merge_subword_attention_fastbpe_and_spm(self) -> None:
        # PhoBERT fastBPE style with @@ continuation and special tokens <s>, </s>
        raw_tokens = ["<s>", "Pin", "trâu", "cam@@", "era", "tệ", "</s>"]
        raw_attn = np.full((NUM_ASPECTS, len(raw_tokens)), 1.0 / len(raw_tokens), dtype=np.float32)
        words, word_attn = merge_subword_attention(raw_tokens, raw_attn)
        assert words == ["Pin", "trâu", "camera", "tệ"]
        assert word_attn.shape == (NUM_ASPECTS, 4)
        assert np.allclose(word_attn.sum(axis=1), 1.0, atol=1e-5)
        # Merged word 'camera' had 2 subwords so its weight should be 2x single-subword weight
        assert word_attn[0, 2] == pytest.approx(2.0 * word_attn[0, 0], abs=1e-5)

        # SentencePiece style (XLM-R)
        spm_tokens = ["<s>", "▁Pin", "▁cam", "era", "▁tệ", "</s>"]
        spm_attn = np.full((NUM_ASPECTS, len(spm_tokens)), 1.0 / len(spm_tokens), dtype=np.float32)
        s_words, s_mat = merge_subword_attention(spm_tokens, spm_attn)
        assert s_words == ["Pin", "camera", "tệ"]
        assert np.allclose(s_mat.sum(axis=1), 1.0, atol=1e-5)


class TestUnitViT5SerializerParserRoundTrip:
    """Verify deterministic ViT5 Seq2Seq target serializer & fault-tolerant parser."""

    def test_canonical_roundtrip_all_patterns(self) -> None:
        # 1. All-None vector <-> "NONE"
        zeros = [0] * NUM_ASPECTS
        s_none = serialize_labels(zeros)
        assert s_none == "NONE"
        assert parse_seq2seq_output(s_none) == zeros

        # 2. Contrasting review vector: BATTERY=Pos, CAMERA=Neg, SCREEN=Pos
        vec = [3, 1, 0, 0, 0, 0, 0, 3, 0, 0]
        s_vec = serialize_labels(vec)
        assert s_vec == "BATTERY#Positive ; CAMERA#Negative ; SCREEN#Positive"
        assert parse_seq2seq_output(s_vec) == vec

        # 3. All 10 aspects active (including SER&ACC and STORAGE)
        all_active = [3, 1, 2, 3, 1, 2, 3, 1, 3, 2]
        s_all = serialize_labels(all_active)
        assert "SER&ACC#Positive" in s_all
        assert "STORAGE#Neutral" in s_all
        assert parse_seq2seq_output(s_all) == all_active

        # 4. 50 randomized 10-aspect vectors round-trip identically
        rng = np.random.default_rng(42)
        for _ in range(50):
            rand_vec = rng.integers(0, 4, size=NUM_ASPECTS).tolist()
            assert parse_seq2seq_output(serialize_labels(rand_vec)) == rand_vec

    def test_fault_tolerant_parser_variants_and_noise(self) -> None:
        # Braced UIT-ViSFD format
        assert parse_seq2seq_output("{BATTERY#Positive}; {CAMERA#Negative}") == [
            3, 1, 0, 0, 0, 0, 0, 0, 0, 0
        ]
        # Colon format & case insensitivity
        assert parse_seq2seq_output("price: neutral; ser&acc: positive.") == [
            0, 0, 0, 0, 0, 0, 2, 0, 3, 0
        ]
        # Vietnamese polarity aliases
        assert parse_seq2seq_output("BATTERY#tích cực ; CAMERA#tiêu cực ; PRICE#trung lập") == [
            3, 1, 0, 0, 0, 0, 2, 0, 0, 0
        ]
        # Duplicate aspect keeps first occurrence deterministically; unknown aspects ignored
        assert parse_seq2seq_output("BATTERY#Positive ; BATTERY#Negative ; UNKNOWN#Positive ; garbage") == [
            3, 0, 0, 0, 0, 0, 0, 0, 0, 0
        ]
        # Empty / None inputs
        assert parse_seq2seq_output("") == [0] * NUM_ASPECTS
        assert parse_seq2seq_output(None) == [0] * NUM_ASPECTS
        assert parse_seq2seq_output("  none. ") == [0] * NUM_ASPECTS

        # Input prompt format
        assert format_seq2seq_input("  Pin trâu  ") == "absa: Pin trâu"

    def test_serialize_wrong_length_raises(self) -> None:
        with pytest.raises(ValueError):
            serialize_labels([0, 1, 2])


# ===========================================================================
# Trained Checkpoint & Real Prediction Artifact Verification (All 3 Tiers)
# ===========================================================================


class TestTier1ClassicalTrainedArtifacts:
    """Verify trained Tier-1 Classical checkpoints, explain(), predictions, and ablation JSON."""

    @pytest.mark.parametrize("model_name", ["classical_svm", "classical_logreg"])
    def test_classical_checkpoint_load_predict_explain(self, model_name: str) -> None:
        ckpt_dir = MODELS_DIR / model_name
        assert ckpt_dir.exists(), f"Missing trained checkpoint: {ckpt_dir}"

        model = ClassicalABSAModel.load(ckpt_dir)
        y_pred, y_prob = model.predict([CONTRAST_SEGMENTED])
        assert y_pred.shape == (1, NUM_ASPECTS)
        assert y_prob.shape == (1, NUM_ASPECTS, 4)
        assert y_pred.min() >= 0 and y_pred.max() <= 3
        assert np.allclose(y_prob.sum(axis=-1), 1.0, atol=1e-4)

        exp = model.explain(CONTRAST_SEGMENTED, top_k=5, include_none=True)
        assert set(exp["predictions"].keys()) == set(ASPECTS)
        assert len(exp["explanations"]) == NUM_ASPECTS
        # At least one active aspect should have non-empty top features
        assert any(len(v["top_features"]) > 0 for v in exp["explanations"].values())

    @pytest.mark.parametrize("model_name", ["classical_svm", "classical_logreg"])
    def test_classical_prediction_jsons_and_metrics(self, model_name: str) -> None:
        _assert_prediction_json_valid(
            PREDICTIONS_DIR / f"{model_name}_dev.json",
            expected_split="dev",
            expected_rows=1112,
            metrics_path=METRICS_DIR / f"{model_name}_dev_metrics.json",
        )
        _assert_prediction_json_valid(
            PREDICTIONS_DIR / f"{model_name}_test.json",
            expected_split="test",
            expected_rows=2224,
            metrics_path=METRICS_DIR / f"{model_name}_test_metrics.json",
        )

    def test_classical_ablation_artifact(self) -> None:
        ablation_path = METRICS_DIR / "classical_ablation.json"
        assert ablation_path.exists(), f"Missing classical ablation JSON: {ablation_path}"
        data = json.loads(ablation_path.read_text(encoding="utf-8"))
        steps = data.get("steps") or data.get("ablation_steps") or data.get("results") or []
        assert len(steps) >= 5, f"Expected >=5 ablation steps, got {len(steps)}"


class TestTier2BiLSTMTrainedArtifacts:
    """Verify trained Tier-2 BiLSTM checkpoints, attention sums, and prediction JSONs."""

    def test_bilstm_attention_checkpoint_and_attention_sums(self) -> None:
        ckpt_dir = MODELS_DIR / "bilstm_attention"
        assert ckpt_dir.exists(), f"Missing trained checkpoint: {ckpt_dir}"

        model = load_bilstm(ckpt_dir, device="cpu")
        y_pred, y_prob = model.predict([CONTRAST_SEGMENTED], device="cpu")
        assert y_pred.shape == (1, NUM_ASPECTS)
        assert y_prob.shape == (1, NUM_ASPECTS, 4)
        assert np.allclose(y_prob.sum(axis=-1), 1.0, atol=1e-4)

        exp = model.explain(CONTRAST_REVIEW, device="cpu")
        assert exp["has_learned_attention"] is True
        tokens = exp["tokens"]
        assert len(tokens) >= 4
        for asp in ASPECTS:
            weights = exp["attention_weights"][asp]
            assert len(weights) == len(tokens)
            assert all(w >= 0.0 for w in weights)
            assert sum(weights) == pytest.approx(1.0, abs=1e-4)

    def test_bilstm_maxpool_ablation_checkpoint(self) -> None:
        ckpt_dir = MODELS_DIR / "bilstm_maxpool"
        assert ckpt_dir.exists(), f"Missing ablation checkpoint: {ckpt_dir}"
        model = load_bilstm(ckpt_dir, device="cpu")
        y_pred, y_prob = model.predict([CONTRAST_SEGMENTED], device="cpu")
        assert y_pred.shape == (1, NUM_ASPECTS)
        assert y_prob.shape == (1, NUM_ASPECTS, 4)

    @pytest.mark.parametrize("model_name", ["bilstm_attention", "bilstm_maxpool"])
    def test_bilstm_prediction_jsons_and_metrics(self, model_name: str) -> None:
        _assert_prediction_json_valid(
            PREDICTIONS_DIR / f"{model_name}_dev.json",
            expected_split="dev",
            expected_rows=1112,
            metrics_path=METRICS_DIR / f"{model_name}_dev_metrics.json",
        )
        _assert_prediction_json_valid(
            PREDICTIONS_DIR / f"{model_name}_test.json",
            expected_split="test",
            expected_rows=2224,
            metrics_path=METRICS_DIR / f"{model_name}_test_metrics.json",
        )


class TestTier3TransformerTrainedArtifacts:
    """Verify trained Tier-3 PhoBERT checkpoint, attention normalization, and prediction JSONs."""

    def test_phobert_multitask_checkpoint_and_attention_sums(self) -> None:
        ckpt_dir = MODELS_DIR / "phobert_multitask"
        assert ckpt_dir.exists(), f"Missing trained checkpoint: {ckpt_dir}"

        model = load_phobert(ckpt_dir, device="cpu")
        assert isinstance(model, PhoBERTMultiTaskABSA)

        exp = model.explain(CONTRAST_SEGMENTED)
        assert len(exp["tokens"]) >= 4
        assert len(exp["raw_tokens"]) >= len(exp["tokens"])
        assert len(exp["label_vector"]) == NUM_ASPECTS
        assert all(v in (0, 1, 2, 3) for v in exp["label_vector"])

        for asp in ASPECTS:
            # Raw non-pad subword attention MUST sum to 1.0
            raw_w = exp["raw_attention"][asp]
            assert len(raw_w) == len(exp["raw_tokens"])
            assert all(w >= 0.0 for w in raw_w)
            assert sum(raw_w) == pytest.approx(1.0, abs=1e-4)

            # Word-level merged attention MUST also sum to 1.0
            word_w = exp["attention_weights"][asp]
            assert len(word_w) == len(exp["tokens"])
            assert all(w >= 0.0 for w in word_w)
            assert sum(word_w) == pytest.approx(1.0, abs=1e-4)

    def test_phobert_vanilla_ablation_checkpoint(self) -> None:
        ckpt_dir = MODELS_DIR / "phobert_vanilla"
        assert ckpt_dir.exists(), f"Missing ablation checkpoint: {ckpt_dir}"
        model = load_phobert(ckpt_dir, device="cpu")
        out = model.predict([CONTRAST_SEGMENTED])
        y_pred, y_prob = out["y_pred"], out["y_prob"]
        assert y_pred.shape == (1, NUM_ASPECTS)
        assert y_prob.shape == (1, NUM_ASPECTS, 4)
        assert y_pred.min() >= 0 and y_pred.max() <= 3
        assert np.allclose(y_prob.sum(axis=-1), 1.0, atol=1e-4)

    @pytest.mark.parametrize("model_name", ["phobert_multitask", "phobert_vanilla"])
    def test_phobert_prediction_jsons_and_metrics(self, model_name: str) -> None:
        _assert_prediction_json_valid(
            PREDICTIONS_DIR / f"{model_name}_dev.json",
            expected_split="dev",
            expected_rows=1112,
            metrics_path=METRICS_DIR / f"{model_name}_dev_metrics.json",
        )
        _assert_prediction_json_valid(
            PREDICTIONS_DIR / f"{model_name}_test.json",
            expected_split="test",
            expected_rows=2224,
            metrics_path=METRICS_DIR / f"{model_name}_test_metrics.json",
        )
