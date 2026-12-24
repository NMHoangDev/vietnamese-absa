"""Unit and dataset sanity tests for Vietnamese pure-NLP preprocessing & UIT-ViSFD data.

Covers:
1. Canonical contract in `src.config` (10 aspects, 4-class labels, paths).
2. Unicode NFC normalization & whitespace cleanup.
3. Vietnamese old-style -> new-style tone normalization (`qu-`/`gi-` & closed-syllable safe).
4. Elongated character collapsing while preserving numeric specs (`5000mAh`, `100`).
5. Domain teencode/slang normalization (`ko->không`, `đt->điện thoại`, `tgdd->thế giới di động`, etc.)
   and unit/spec protection (`500k`, `4k`, `64gb`).
6. Emoji & emoticon sentiment mapping (`👍 -> emoji_pos`, `😡 -> emoji_neg`).
7. Vietnamese word segmentation via `pyvi` (`màn_hình`, `điện_thoại`) & emoji token preservation.
8. Ablation toggle flags (`normalize_teencode`, `word_segment`, `map_emoji`, `lowercase`).
9. VLSP-2018 adapter parsing and round-trip serialization.
10. Real UIT-ViSFD processed dataset integrity: 11,122 total rows across train/dev/test,
    valid 10-element vectors in `{0, 1, 2, 3}`, schema consistency, zero exact raw text leakage.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
import pytest

from src.config import (
    ASPECTS,
    DATA_PROCESSED_DIR,
    ID_TO_LABEL,
    LABEL_TO_ID,
    NUM_ASPECTS,
    POLARITY_LABELS,
    SEED,
)
from src.data.dataset import (
    compute_aspect_pos_weights,
    compute_class_weights,
    extract_label_matrix,
    load_all_splits,
    load_split,
)
from src.data.preprocess import (
    VietnamesePreprocessor,
    collapse_elongated_chars,
    detect_contrast_markers,
    detect_negation_markers,
    map_emojis_to_tokens,
    normalize_teencode,
    normalize_unicode_nfc,
    normalize_vietnamese_tone,
    preprocess_pair,
    preprocess_text,
    segment_vietnamese_words,
)
from src.data.teencode import MULTIWORD_TEENCODE_MAP, TEENCODE_DICT
from src.data.vlsp_adapter import (
    VLSP2018_RESTAURANT_ASPECTS,
    format_vlsp_records,
    load_vlsp_file,
    parse_vlsp_label_line,
)


class TestCanonicalConfigContract:
    """Verify the shared project contract in `src/config.py`."""

    def test_aspects_exact_order(self) -> None:
        expected = [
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
        assert ASPECTS == expected
        assert NUM_ASPECTS == 10

    def test_label_mappings_and_seed(self) -> None:
        assert LABEL_TO_ID == {"None": 0, "Negative": 1, "Neutral": 2, "Positive": 3}
        assert ID_TO_LABEL == {0: "None", 1: "Negative", 2: "Neutral", 3: "Positive"}
        assert POLARITY_LABELS == ["Negative", "Neutral", "Positive"]
        assert SEED == 42


class TestPureNLPVietnamesePreprocessing:
    """Unit tests for every stage of `src.data.preprocess`."""

    def test_unicode_nfc_normalization(self) -> None:
        # Construct NFD decomposed Vietnamese string
        nfd = unicodedata.normalize("NFD", "Điện thoại màn hình đẹp lắm!\u200b  \n\t ")
        assert not unicodedata.is_normalized("NFC", nfd)
        norm = normalize_unicode_nfc(nfd)
        assert unicodedata.is_normalized("NFC", norm)
        assert norm == "Điện thoại màn hình đẹp lắm!"

    def test_vietnamese_tone_normalization(self) -> None:
        assert normalize_vietnamese_tone("hoà bình, thuỷ tinh, khoẻ mạnh, toà nhà") == (
            "hòa bình, thủy tinh, khỏe mạnh, tòa nhà"
        )
        # Phonological guards: qu- and closed syllables must NOT be corrupted
        assert normalize_vietnamese_tone("quà tặng quý giá, quỷ, hoàn toàn, quyền lợi") == (
            "quà tặng quý giá, quỷ, hoàn toàn, quyền lợi"
        )

    def test_elongated_character_collapsing(self) -> None:
        assert collapse_elongated_chars("đẹpppppp quáaaaa tốtttt!!!") == "đẹp quá tốt!"
        assert collapse_elongated_chars("quáaaa tệeee nhỏooo") == "quá tệ nhỏ"
        # Valid numbers, Vietnamese diphthongs/ưu words, and common tech words must remain intact
        assert collapse_elongated_chars("Pin 5000mAh oppo app 100%") == "Pin 5000mAh oppo app 100%"
        assert collapse_elongated_chars("lưu trữ cứu dữ liệu hòa của sữa xoong") == (
            "lưu trữ cứu dữ liệu hòa của sữa xoong"
        )

    def test_teencode_dictionary_and_mapping(self) -> None:
        # Dictionary size and non-identity invariant
        assert len(TEENCODE_DICT) + len(MULTIWORD_TEENCODE_MAP) >= 150
        for k, v in TEENCODE_DICT.items():
            assert k != v, f"Identity teencode entry found: {k}"

        assert normalize_teencode("đt này xài ko dc mượt lắm") == "điện thoại này xài không được mượt lắm"
        assert "không" in normalize_teencode("ko có j chê")
        assert "nhân viên" in normalize_teencode("nv tgdd tư vấn rất ok")
        assert "thế giới di động" in normalize_teencode("nv tgdd tư vấn rất ok")
        assert "bình thường" in normalize_teencode("camera chụp bt")

        # Numeric specs and units must never be mangled ('k' -> 'không' must NOT hit '500k' / '4k')
        spec_out = normalize_teencode("Giá 500k quay video 4k pin 5000mAh bản 64gb máy a50")
        assert "500k" in spec_out
        assert "4k" in spec_out
        assert "5000mAh" in spec_out
        assert "64gb" in spec_out
        assert "a50" in spec_out

    def test_emoji_sentiment_mapping_and_segmentation_preservation(self) -> None:
        mapped = map_emojis_to_tokens("Pin trâu 👍 nhưng camera tệ 😡")
        assert "emoji_pos" in mapped
        assert "emoji_neg" in mapped

        seg = segment_vietnamese_words(mapped)
        assert "emoji_pos" in seg
        assert "emoji_neg" in seg
        assert "emoji _ pos" not in seg
        assert "emoji _ neg" not in seg

    def test_pyvi_word_segmentation(self) -> None:
        seg = segment_vietnamese_words("Màn hình điện thoại rất đẹp và nhân viên nhiệt tình")
        assert "Màn_hình" in seg or "màn_hình" in seg.lower()
        assert "điện_thoại" in seg.lower()
        assert "nhân_viên" in seg.lower()

    def test_ablation_toggles(self) -> None:
        raw = "Đt màn hình đẹpppp nhưng ko ổn 👍"

        # Default: teencode ON, word_segment ON, map_emoji ON, lowercase OFF
        full = preprocess_text(raw)
        assert "điện_thoại" in full.lower()
        assert "màn_hình" in full.lower()
        assert "không" in full
        assert "emoji_pos" in full

        # Teencode OFF
        no_tc = preprocess_text(raw, normalize_teencode=False, word_segment=False)
        assert "ko" in no_tc.lower()
        assert "đt" in no_tc.lower()

        # Word segmentation OFF
        no_seg = preprocess_text(raw, word_segment=False)
        assert "màn_hình" not in no_seg
        assert "màn hình" in no_seg

        # Emoji mapping OFF
        no_emoji = preprocess_text(raw, map_emoji=False, word_segment=False)
        assert "emoji_pos" not in no_emoji
        assert "👍" in no_emoji

        # Lowercase ON
        lowered = preprocess_text(raw, lowercase=True, word_segment=False)
        assert lowered == lowered.lower()

    def test_preprocessor_class_trace_and_pair(self) -> None:
        prep = VietnamesePreprocessor()
        sample = "Đt pin trâu, màn hình đẹp nhưng cam chụp đêm ko nét 😡"
        pair = prep.process_pair(sample)
        assert "text_norm" in pair and "text_segmented" in pair
        assert "màn_hình" in pair["text_segmented"]

        trace = prep.trace(sample)
        assert trace["raw"] == sample
        assert "không" in trace["normalized"]
        assert "màn_hình" in trace["word_segmented"]
        assert any(item["source"] == "ko" and item["target"] == "không" for item in trace["detected_teencode"])
        assert "nhưng" in trace["detected_contrast_markers"]
        assert "không" in trace["detected_negation_markers"]

        # Direct cue detectors
        assert "nhưng" in detect_contrast_markers("Pin trâu nhưng máy nóng")
        assert "không" in detect_negation_markers("Camera không đẹp")

    def test_preprocess_pair_empty_input(self) -> None:
        pair = preprocess_pair("   ")
        assert pair == {"text_norm": "", "text_segmented": ""}


class TestVLSPAdapter:
    """Verify VLSP-2018 ABSA parser and round-trip serialization."""

    def test_vlsp_parse_and_roundtrip(self, tmp_path: Path) -> None:
        sample_txt = (
            "#1\n"
            "Đồ ăn rất ngon, nhân viên phục vụ nhiệt tình nhưng giá hơi đắt.\n"
            "{FOOD#QUALITY, positive}, {SERVICE#GENERAL, positive}, {RESTAURANT#PRICES, negative}\n\n"
            "#2\n"
            "Không gian quán bình thường.\n"
            "{AMBIENCE#GENERAL, neutral}\n"
        )
        fp = tmp_path / "vlsp_sample.txt"
        fp.write_text(sample_txt, encoding="utf-8")

        records, aspects = load_vlsp_file(fp, run_preprocess=True)
        assert len(records) == 2
        assert aspects == VLSP2018_RESTAURANT_ASPECTS
        assert records[0]["labels"]["FOOD#QUALITY"] == LABEL_TO_ID["Positive"]
        assert records[0]["labels"]["SERVICE#GENERAL"] == LABEL_TO_ID["Positive"]
        assert records[0]["labels"]["RESTAURANT#PRICES"] == LABEL_TO_ID["Negative"]
        assert records[1]["labels"]["AMBIENCE#GENERAL"] == LABEL_TO_ID["Neutral"]

        serialized = format_vlsp_records(records)
        fp2 = tmp_path / "vlsp_roundtrip.txt"
        fp2.write_text(serialized, encoding="utf-8")
        records2, _ = load_vlsp_file(fp2, run_preprocess=False)
        assert [r["label_vector"] for r in records2] == [r["label_vector"] for r in records]

        parsed = parse_vlsp_label_line("{FOOD#QUALITY#positive}, {SERVICE#GENERAL, negative}")
        assert parsed == {"FOOD#QUALITY": 3, "SERVICE#GENERAL": 1}


class TestRealUITViSFDDatasetIntegrity:
    """Sanity checks on the authentic processed UIT-ViSFD splits (11,122 rows)."""

    def test_split_counts_and_total_11122(self) -> None:
        splits = load_all_splits(DATA_PROCESSED_DIR)
        assert len(splits["train"]) == 7786
        assert len(splits["dev"]) == 1112
        assert len(splits["test"]) == 2224
        total = sum(len(v) for v in splits.values())
        assert total == 11122

    def test_record_schema_and_label_vectors(self) -> None:
        required_keys = {"id", "text", "text_norm", "text_segmented", "labels", "label_vector", "n_stars"}
        for split_name in ("train", "dev", "test"):
            records = load_split(split_name, DATA_PROCESSED_DIR)
            for rec in records:
                assert required_keys.issubset(rec.keys())
                assert isinstance(rec["id"], int)
                assert isinstance(rec["text"], str) and len(rec["text"].strip()) > 0
                assert isinstance(rec["text_norm"], str)
                assert isinstance(rec["text_segmented"], str)
                assert unicodedata.is_normalized("NFC", rec["text_norm"])

                vec = rec["label_vector"]
                assert isinstance(vec, list) and len(vec) == 10
                assert all(isinstance(v, int) and v in (0, 1, 2, 3) for v in vec)
                assert [rec["labels"][a] for a in ASPECTS] == vec

                if rec["n_stars"] is not None:
                    assert isinstance(rec["n_stars"], int) and 1 <= rec["n_stars"] <= 5

            y = extract_label_matrix(records)
            assert y.shape == (len(records), 10)
            assert y.min() >= 0 and y.max() <= 3
            # Every canonical aspect must appear at least once in train
            if split_name == "train":
                assert np.all((y > 0).sum(axis=0) > 0)

    def test_zero_exact_raw_text_leakage_across_splits(self) -> None:
        splits = load_all_splits(DATA_PROCESSED_DIR)
        train_texts = {r["text"].strip() for r in splits["train"]}
        dev_texts = {r["text"].strip() for r in splits["dev"]}
        test_texts = {r["text"].strip() for r in splits["test"]}

        assert len(train_texts & dev_texts) == 0, "Exact raw text leakage between train and dev!"
        assert len(train_texts & test_texts) == 0, "Exact raw text leakage between train and test!"
        assert len(dev_texts & test_texts) == 0, "Exact raw text leakage between dev and test!"

    def test_eda_stats_and_class_weight_helpers(self) -> None:
        eda_path = DATA_PROCESSED_DIR / "eda_stats.json"
        assert eda_path.exists()
        eda = json.loads(eda_path.read_text(encoding="utf-8"))
        # Verify total count is recorded consistently
        assert "11122" in json.dumps(eda)

        train_recs = load_split("train", DATA_PROCESSED_DIR)
        cw = compute_class_weights(train_recs)
        pw = compute_aspect_pos_weights(train_recs)
        assert cw.shape == (10, 4) and np.all(np.isfinite(cw)) and np.all(cw > 0)
        assert pw.shape == (10,) and np.all(np.isfinite(pw)) and np.all(pw >= 1.0)
