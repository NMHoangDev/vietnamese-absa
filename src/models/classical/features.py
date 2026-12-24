"""Pure-NLP Vietnamese feature engineering pipeline for Tier-1 Classical ABSA.

Combines three complementary sparse/dense representations via ``FeatureUnion``:
1. Word-level TF-IDF ``(1, 2)`` with ``sublinear_tf=True`` (preserves Vietnamese
   diacritics and ``pyvi`` underscore compounds such as ``màn_hình``).
2. Character-within-word (``char_wb``) TF-IDF ``(3, 5)`` capturing Vietnamese
   subword morphology, misspellings, technical specs, and OOV teencode/slang.
3. Custom pure-NLP Vietnamese linguistic features (negation markers, contrasting
   conjunctions, 10-aspect keyword cue counts, sentiment/hedging lexicons,
   punctuation/emoji/star-mention signals, and review length structure).
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

try:
    from src.config import ASPECTS
except ImportError:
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


# ---------------------------------------------------------------------------
# Pure-NLP Vietnamese Linguistic Dictionaries & Compiled Patterns
# ---------------------------------------------------------------------------

NEGATION_MARKERS: Tuple[str, ...] = (
    "không",
    "chưa",
    "chẳng",
    "chả",
    "đừng",
    "ko",
    "k",
    "kh",
    "hk",
    "khong",
    "chua",
    "kém",
    "thiếu",
    "hết",
    "mất",
)

NEGATION_SENTIMENT_PHRASES: Tuple[str, ...] = (
    "không tốt",
    "không đẹp",
    "không bền",
    "không ổn",
    "không nên",
    "không đáng",
    "không mượt",
    "không nhạy",
    "không thích",
    "không hài lòng",
    "không ưng",
    "không nhanh",
    "không rõ",
    "không sắc nét",
    "không nóng",
    "không lag",
    "không giật",
    "không đơ",
    "không tệ",
    "chưa tốt",
    "chưa ổn",
    "chưa đẹp",
    "chưa hài lòng",
    "chẳng tốt",
    "chả tốt",
    "đừng mua",
)

CONTRAST_MARKERS: Tuple[str, ...] = (
    "nhưng",
    "nhưng mà",
    "tuy nhiên",
    "tuy",
    "mặc dù",
    "dù",
    "song",
    "cơ mà",
    "mỗi tội",
    "chỉ có điều",
    "có điều",
    "tiếc là",
    "trừ",
    "ngoại trừ",
    "nhược điểm",
    "khuyết điểm",
    "bù lại",
    "ngược lại",
)

POSITIVE_LEXICON: Tuple[str, ...] = (
    "tốt",
    "đẹp",
    "mượt",
    "mượt mà",
    "nhanh",
    "trâu",
    "bền",
    "ổn",
    "ổn định",
    "ngon",
    "hài lòng",
    "ưng",
    "ưng ý",
    "xịn",
    "đỉnh",
    "tuyệt",
    "tuyệt vời",
    "rẻ",
    "hợp lý",
    "phải chăng",
    "nhiệt tình",
    "thân thiện",
    "chu đáo",
    "sắc nét",
    "rõ nét",
    "nét",
    "sáng",
    "sang",
    "sang trọng",
    "nhẹ",
    "mỏng",
    "mát",
    "êm",
    "ok",
    "oke",
    "okela",
    "đáng tiền",
    "xứng đáng",
    "chất lượng",
    "thích",
    "xuất sắc",
    "hoàn hảo",
    "tiện lợi",
    "nhạy",
    "cứng cáp",
    "tuyệt đẹp",
    "emoji_pos",
)

NEGATIVE_LEXICON: Tuple[str, ...] = (
    "tệ",
    "xấu",
    "lag",
    "lác",
    "giật",
    "đơ",
    "treo",
    "chậm",
    "nóng",
    "hao",
    "tuột",
    "tụt",
    "chai",
    "yếu",
    "mờ",
    "nhòe",
    "rè",
    "lỗi",
    "hỏng",
    "hư",
    "vỡ",
    "trầy",
    "xước",
    "đắt",
    "mắc",
    "chát",
    "thất vọng",
    "chán",
    "dở",
    "kém",
    "cùi",
    "bực",
    "tồi",
    "lừa",
    "hối hận",
    "bỏ đi",
    "rỗ",
    "chói",
    "loạn",
    "văng",
    "khó chịu",
    "phí tiền",
    "tốn tiền",
    "nhạt",
    "tối",
    "nhiễu",
    "emoji_neg",
)

NEUTRAL_HEDGE_LEXICON: Tuple[str, ...] = (
    "bình thường",
    "tạm",
    "tạm ổn",
    "tạm được",
    "cũng được",
    "tương đối",
    "khá",
    "chấp nhận",
    "trung bình",
    "đủ dùng",
    "vừa phải",
    "ổn áp",
    "hơi",
    "tùy",
    "tạm chấp nhận",
    "không nổi bật",
    "bình dân",
)

INTENSIFIER_LEXICON: Tuple[str, ...] = (
    "rất",
    "quá",
    "cực",
    "cực kỳ",
    "siêu",
    "hết sức",
    "vô cùng",
    "thật sự",
    "thực sự",
    "hơi",
    "khá",
    "vãi",
    "lắm",
    "luôn",
)

ASPECT_KEYWORDS: dict[str, Tuple[str, ...]] = {
    "BATTERY": (
        "pin",
        "sạc",
        "sac",
        "mah",
        "trâu",
        "chai",
        "hao pin",
        "tốn pin",
        "hết pin",
        "yếu pin",
        "tụt pin",
        "tuột pin",
        "dung lượng pin",
        "cục sạc",
        "sạc nhanh",
        "dây sạc",
        "cáp sạc",
        "ổ cắm",
        "thời lượng pin",
        "onscreen",
        "sạc đầy",
    ),
    "CAMERA": (
        "camera",
        "cam",
        "chụp",
        "chup",
        "ảnh",
        "hình ảnh",
        "quay",
        "video",
        "selfie",
        "tự sướng",
        "zoom",
        "flash",
        "lấy nét",
        "góc rộng",
        "xóa phông",
        "ống kính",
        "pixel",
        "mp",
        "chụp đêm",
        "thiếu sáng",
        "chụp hình",
        "chụp ảnh",
        "cam trước",
        "cam sau",
    ),
    "DESIGN": (
        "thiết kế",
        "ngoại hình",
        "kiểu dáng",
        "màu",
        "màu sắc",
        "viền",
        "vỏ",
        "lưng",
        "mặt lưng",
        "mỏng",
        "dày",
        "nhẹ",
        "nặng",
        "cầm",
        "cầm nắm",
        "sang",
        "sang trọng",
        "đẹp mắt",
        "hình thức",
        "khung",
        "nhựa",
        "kim loại",
        "mặt kính",
        "tai thỏ",
        "giọt nước",
        "nốt ruồi",
        "bo tròn",
        "vuông vức",
        "cứng cáp",
        "bóng",
        "nhám",
        "bám vân tay",
    ),
    "FEATURES": (
        "vân tay",
        "khuôn mặt",
        "face id",
        "faceid",
        "mở khóa",
        "wifi",
        "wi-fi",
        "4g",
        "5g",
        "bluetooth",
        "sóng",
        "bắt sóng",
        "sim",
        "loa",
        "âm thanh",
        "mic",
        "micro",
        "nghe gọi",
        "chống nước",
        "cảm biến",
        "gps",
        "nfc",
        "hồng ngoại",
        "tính năng",
        "chức năng",
        "bảo mật",
        "hệ điều hành",
        "android",
        "ios",
        "cập nhật",
        "ứng dụng",
        "app",
        "thông báo",
        "rung",
        "chuông",
        "bluetooth",
        "kết nối",
    ),
    "GENERAL": (
        "máy",
        "điện thoại",
        "sản phẩm",
        "đt",
        "dt",
        "sp",
        "hàng",
        "tổng thể",
        "nói chung",
        "dùng",
        "sử dụng",
        "mua",
        "hài lòng",
        "chất lượng",
        "tuyệt vời",
        "thất vọng",
        "tốt",
        "ổn",
        "ngon",
        "ưng",
        "thích",
        "đáng mua",
        "khuyên",
    ),
    "PERFORMANCE": (
        "hiệu năng",
        "cấu hình",
        "chơi game",
        "game",
        "pubg",
        "liên quân",
        "lien quan",
        "lq",
        "free fire",
        "ff",
        "lag",
        "lác",
        "giật",
        "đơ",
        "treo",
        "mượt",
        "mượt mà",
        "nhanh",
        "chậm",
        "chip",
        "cpu",
        "snapdragon",
        "exynos",
        "mediatek",
        "helio",
        "dimensity",
        "nóng",
        "nóng máy",
        "ấm",
        "tản nhiệt",
        "đa nhiệm",
        "load",
        "fps",
        "xử lý",
        "tốc độ",
        "văng",
        "reset",
        "khởi động",
        "mạnh",
    ),
    "PRICE": (
        "giá",
        "tiền",
        "tầm giá",
        "phân khúc",
        "rẻ",
        "đắt",
        "mắc",
        "chát",
        "hợp lý",
        "phải chăng",
        "đáng tiền",
        "xứng đáng",
        "triệu",
        "củ",
        "nghìn",
        "ngàn",
        "khuyến mãi",
        "giảm giá",
        "trả góp",
        "ưu đãi",
        "kinh tế",
        "túi tiền",
        "chi phí",
        "phí tiền",
        "tầm trung",
        "giá rẻ",
    ),
    "SCREEN": (
        "màn hình",
        "màn",
        "hiển thị",
        "độ phân giải",
        "full hd",
        "hd",
        "amoled",
        "oled",
        "ips",
        "lcd",
        "tần số quét",
        "90hz",
        "120hz",
        "độ sáng",
        "ánh sáng",
        "sắc nét",
        "rỗ",
        "ám vàng",
        "ám xanh",
        "chói",
        "loạn cảm ứng",
        "cảm ứng",
        "tràn viền",
        "kích thước",
        "inch",
        "xem phim",
        "mặt kính",
        "nét",
        "màu hiển thị",
    ),
    "SER&ACC": (
        "nhân viên",
        "phục vụ",
        "tư vấn",
        "bảo hành",
        "đổi trả",
        "giao hàng",
        "ship",
        "shipper",
        "đóng gói",
        "shop",
        "cửa hàng",
        "tgdd",
        "thế giới di động",
        "đmx",
        "điện máy xanh",
        "fpt",
        "cellphones",
        "phụ kiện",
        "tai nghe",
        "ốp",
        "ốp lưng",
        "cường lực",
        "miếng dán",
        "hộp",
        "quà",
        "tặng",
        "nhiệt tình",
        "thân thiện",
        "chu đáo",
        "thái độ",
        "dịch vụ",
        "hỗ trợ",
        "chăm sóc",
        "kỹ thuật",
        "bảo vệ",
        "chi nhánh",
    ),
    "STORAGE": (
        "bộ nhớ",
        "dung lượng",
        "ram",
        "rom",
        "gb",
        "tb",
        "thẻ nhớ",
        "sd",
        "lưu trữ",
        "đầy bộ nhớ",
        "bộ nhớ trong",
        "bộ nhớ đệm",
        "trống",
        "32gb",
        "64gb",
        "128gb",
        "256gb",
        "512gb",
        "32g",
        "64g",
        "128g",
        "256g",
        "2gb",
        "3gb",
        "4gb",
        "6gb",
        "8gb",
        "12gb",
        "16gb",
    ),
}

POS_EMOJI_CHARS = set("👍👌❤♥😍🥰😘😊😁😄😃😀😉😎👏🙌💯⭐🌟✨🔥💪🎉🎊🤗🥳")
NEG_EMOJI_CHARS = set("👎😡😠🤬😢😭😤💔😞😔😒🙁☹😣😖😫😩🙄😓😥")

TOKEN_RE = re.compile(r"(?u)\b\w+\b")
DIGIT_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)?(?:gb|g|tb|mah|hz|mp|k|tr|m)?\b", re.IGNORECASE)
CLAUSE_SEP_RE = re.compile(r"[,;.\n/]+")
STAR_HIGH_RE = re.compile(r"(?<!\d)[45]\s*(?:sao|\*|★|⭐)", re.IGNORECASE)
STAR_LOW_RE = re.compile(r"(?<!\d)[12]\s*(?:sao|\*|★|⭐)", re.IGNORECASE)
STAR_MID_RE = re.compile(r"(?<!\d)3\s*(?:sao|\*|★|⭐)", re.IGNORECASE)


def _compile_phrase_regex(phrases: Sequence[str]) -> Tuple[frozenset[str], Optional[re.Pattern]]:
    """Split a lexicon into fast O(1) unigram tokens and a compiled multi-word regex."""
    unigrams = frozenset(p.lower() for p in phrases if " " not in p and "-" not in p)
    multi = sorted({p.lower() for p in phrases if " " in p or "-" in p}, key=len, reverse=True)
    pattern = (
        re.compile(r"(?<!\w)(?:" + "|".join(re.escape(m) for m in multi) + r")(?!\w)", re.UNICODE)
        if multi
        else None
    )
    return unigrams, pattern


_NEG_UNI, _NEG_MULTI = _compile_phrase_regex(NEGATION_MARKERS)
_NEG_PAIR_UNI, _NEG_PAIR_MULTI = _compile_phrase_regex(NEGATION_SENTIMENT_PHRASES)
_CONTRAST_UNI, _CONTRAST_MULTI = _compile_phrase_regex(CONTRAST_MARKERS)
_POS_UNI, _POS_MULTI = _compile_phrase_regex(POSITIVE_LEXICON)
_NEG_LEX_UNI, _NEG_LEX_MULTI = _compile_phrase_regex(NEGATIVE_LEXICON)
_NEU_UNI, _NEU_MULTI = _compile_phrase_regex(NEUTRAL_HEDGE_LEXICON)
_INTENS_UNI, _INTENS_MULTI = _compile_phrase_regex(INTENSIFIER_LEXICON)
_ASPECT_COMPILED = {
    aspect: _compile_phrase_regex(ASPECT_KEYWORDS.get(aspect, ()))
    for aspect in ASPECTS
}


def _count_matches(
    tokens_split: List[str],
    tokens_raw: List[str],
    text_spaced: str,
    unigrams: frozenset[str],
    multi_pattern: Optional[re.Pattern],
) -> int:
    """Count unigram and multi-word phrase matches across both raw & split tokens."""
    # Check both split tokens (màn, hình) and raw tokens (emoji_pos, etc.)
    uni_count = sum(1 for tok in tokens_split if tok in unigrams)
    # Count raw underscore tokens that exist verbatim in unigrams (e.g. emoji_pos)
    uni_count += sum(1 for tok in tokens_raw if "_" in tok and tok in unigrams)
    multi_count = len(multi_pattern.findall(text_spaced)) if multi_pattern is not None else 0
    return uni_count + multi_count


class VietnameseLinguisticFeatures(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer extracting 36 pure-NLP Vietnamese linguistic features.

    Designed to work seamlessly on raw, normalized, and ``pyvi`` word-segmented
    Vietnamese smartphone reviews while remaining fully picklable with ``joblib``.
    """

    def __init__(self, aspects: Optional[Sequence[str]] = None) -> None:
        self.aspects = list(aspects) if aspects is not None else list(ASPECTS)

    def fit(self, X: Iterable[str], y: Optional[np.ndarray] = None) -> "VietnameseLinguisticFeatures":
        self._feature_names_ = np.asarray(self._build_feature_names(), dtype=object)
        return self

    def _build_feature_names(self) -> List[str]:
        names = [
            "negation_count",
            "has_negation",
            "negation_ratio",
            "negation_sentiment_pair_count",
            "contrast_count",
            "has_contrast",
            "pos_cue_count",
            "neg_cue_count",
            "neu_hedge_count",
            "intensifier_count",
            "net_sentiment_ratio",
        ]
        for aspect in self.aspects:
            names.append(f"aspect_cue_{aspect}")
        names.extend(
            [
                "num_aspect_cues_active",
                "exclamation_count",
                "question_count",
                "clause_sep_count",
                "emoji_pos_count",
                "emoji_neg_count",
                "star_high_mention",
                "star_low_mention",
                "star_mid_mention",
                "uppercase_ratio",
                "digit_token_count",
                "char_length_log",
                "word_count_log",
                "avg_word_len",
                "compound_word_ratio",
            ]
        )
        return names

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        if hasattr(self, "_feature_names_"):
            return self._feature_names_
        return np.asarray(self._build_feature_names(), dtype=object)

    def _extract_single(self, text: str) -> List[float]:
        raw = "" if text is None else unicodedata.normalize("NFC", str(text))
        text_lower = raw.lower()
        text_spaced = text_lower.replace("_", " ")

        tokens_raw = TOKEN_RE.findall(text_lower)
        tokens_split = TOKEN_RE.findall(text_spaced)
        n_tokens = len(tokens_split)
        n_raw_tokens = len(tokens_raw)

        # 1. Negation & Contrast cues
        neg_cnt = _count_matches(tokens_split, tokens_raw, text_spaced, _NEG_UNI, _NEG_MULTI)
        neg_pair_cnt = _count_matches(
            tokens_split, tokens_raw, text_spaced, _NEG_PAIR_UNI, _NEG_PAIR_MULTI
        )
        contrast_cnt = _count_matches(
            tokens_split, tokens_raw, text_spaced, _CONTRAST_UNI, _CONTRAST_MULTI
        )

        # 2. Sentiment & Hedging lexicon cues
        pos_cnt = _count_matches(tokens_split, tokens_raw, text_spaced, _POS_UNI, _POS_MULTI)
        neg_lex_cnt = _count_matches(
            tokens_split, tokens_raw, text_spaced, _NEG_LEX_UNI, _NEG_LEX_MULTI
        )
        neu_cnt = _count_matches(tokens_split, tokens_raw, text_spaced, _NEU_UNI, _NEU_MULTI)
        intens_cnt = _count_matches(
            tokens_split, tokens_raw, text_spaced, _INTENS_UNI, _INTENS_MULTI
        )
        net_sent_ratio = (pos_cnt - neg_lex_cnt) / (pos_cnt + neg_lex_cnt + 1.0)

        # 3. Per-aspect keyword cues
        aspect_feats: List[float] = []
        active_aspects = 0
        for aspect in self.aspects:
            uni, multi = _ASPECT_COMPILED.get(aspect, (frozenset(), None))
            cnt = _count_matches(tokens_split, tokens_raw, text_spaced, uni, multi)
            if cnt > 0:
                active_aspects += 1
            aspect_feats.append(math.log1p(cnt))

        # 4. Punctuation, Emoji, Star Mentions & Structural Length Features
        excl_cnt = raw.count("!")
        quest_cnt = raw.count("?")
        clause_cnt = len(CLAUSE_SEP_RE.findall(raw))

        emoji_pos_cnt = sum(1 for ch in raw if ch in POS_EMOJI_CHARS) + sum(
            1 for tok in tokens_raw if tok == "emoji_pos"
        )
        emoji_neg_cnt = sum(1 for ch in raw if ch in NEG_EMOJI_CHARS) + sum(
            1 for tok in tokens_raw if tok == "emoji_neg"
        )

        star_high = 1.0 if STAR_HIGH_RE.search(text_spaced) else 0.0
        star_low = 1.0 if STAR_LOW_RE.search(text_spaced) else 0.0
        star_mid = 1.0 if STAR_MID_RE.search(text_spaced) else 0.0

        alpha_chars = sum(1 for ch in raw if ch.isalpha())
        upper_chars = sum(1 for ch in raw if ch.isupper())
        upper_ratio = (upper_chars / alpha_chars) if alpha_chars > 0 else 0.0

        digit_cnt = len(DIGIT_TOKEN_RE.findall(text_spaced))
        char_len_log = math.log1p(len(raw))
        word_cnt_log = math.log1p(n_tokens)
        avg_word_len = (
            min(sum(len(t) for t in tokens_split) / n_tokens, 15.0) / 15.0
            if n_tokens > 0
            else 0.0
        )
        compound_cnt = sum(
            1 for tok in tokens_raw if "_" in tok and not tok.startswith("emoji_")
        )
        compound_ratio = (compound_cnt / n_raw_tokens) if n_raw_tokens > 0 else 0.0

        row: List[float] = [
            math.log1p(neg_cnt),
            1.0 if neg_cnt > 0 else 0.0,
            neg_cnt / max(n_tokens, 1),
            math.log1p(neg_pair_cnt),
            math.log1p(contrast_cnt),
            1.0 if contrast_cnt > 0 else 0.0,
            math.log1p(pos_cnt),
            math.log1p(neg_lex_cnt),
            math.log1p(neu_cnt),
            math.log1p(intens_cnt),
            net_sent_ratio,
        ]
        row.extend(aspect_feats)
        row.extend(
            [
                active_aspects / max(len(self.aspects), 1),
                math.log1p(excl_cnt),
                math.log1p(quest_cnt),
                math.log1p(clause_cnt),
                math.log1p(emoji_pos_cnt),
                math.log1p(emoji_neg_cnt),
                star_high,
                star_low,
                star_mid,
                upper_ratio,
                math.log1p(digit_cnt),
                char_len_log,
                word_cnt_log,
                avg_word_len,
                compound_ratio,
            ]
        )
        return row

    def transform(self, X: Iterable[str]) -> sparse.csr_matrix:
        rows = [self._extract_single(text) for text in X]
        if not rows:
            n_cols = len(self._build_feature_names())
            return sparse.csr_matrix((0, n_cols), dtype=np.float32)
        arr = np.asarray(rows, dtype=np.float32)
        return sparse.csr_matrix(arr, dtype=np.float32)


def build_feature_pipeline(
    use_word_ngram: bool = True,
    use_char_ngram: bool = True,
    use_lexicon: bool = True,
    word_ngram_range: Tuple[int, int] = (1, 2),
    char_ngram_range: Tuple[int, int] = (3, 5),
    max_word_features: Optional[int] = 45000,
    max_char_features: Optional[int] = 75000,
    word_min_df: int = 2,
    char_min_df: int = 3,
    lexicon_weight: float = 0.35,
    aspects: Optional[Sequence[str]] = None,
) -> FeatureUnion:
    """Build the configurable Pure-NLP ``FeatureUnion`` pipeline.

    Args:
        use_word_ngram: Include Word TF-IDF ``(1, 2)`` with ``sublinear_tf=True``.
        use_char_ngram: Include Character-within-word (``char_wb``) TF-IDF ``(3, 5)``.
        use_lexicon: Include scaled 36-dim Vietnamese linguistic feature transformer.
        word_ngram_range: N-gram bounds for word TF-IDF.
        char_ngram_range: N-gram bounds for ``char_wb`` TF-IDF.
        max_word_features: Vocabulary cap for word TF-IDF.
        max_char_features: Vocabulary cap for char TF-IDF.
        word_min_df: Minimum document frequency for word n-grams.
        char_min_df: Minimum document frequency for char n-grams.
        lexicon_weight: Relative scaling weight for linguistic features inside ``FeatureUnion``.
        aspects: Ordered list of canonical aspects (defaults to UIT-ViSFD 10 aspects).

    Returns:
        Configured ``sklearn.pipeline.FeatureUnion``.
    """
    transformers = []
    weights = {}

    if use_word_ngram:
        word_tfidf = TfidfVectorizer(
            analyzer="word",
            ngram_range=word_ngram_range,
            sublinear_tf=True,
            min_df=word_min_df,
            max_df=0.98,
            max_features=max_word_features,
            lowercase=True,
            strip_accents=None,
            # Keep 1-char Vietnamese/rating/slang tokens (e.g. "k", "5", "1") and "_" compounds
            token_pattern=r"(?u)\b\w+\b",
            norm="l2",
            dtype=np.float32,
        )
        transformers.append(("word", word_tfidf))
        weights["word"] = 1.0

    if use_char_ngram:
        char_tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=char_ngram_range,
            sublinear_tf=True,
            min_df=char_min_df,
            max_df=0.98,
            max_features=max_char_features,
            lowercase=True,
            strip_accents=None,
            norm="l2",
            dtype=np.float32,
        )
        transformers.append(("char", char_tfidf))
        weights["char"] = 1.0

    if use_lexicon:
        lexicon_pipe = Pipeline(
            steps=[
                ("extract", VietnameseLinguisticFeatures(aspects=aspects)),
                ("scale", MaxAbsScaler()),
            ]
        )
        transformers.append(("lexicon", lexicon_pipe))
        weights["lexicon"] = float(lexicon_weight)

    if not transformers:
        raise ValueError(
            "At least one feature branch (use_word_ngram, use_char_ngram, use_lexicon) must be True."
        )

    return FeatureUnion(transformer_list=transformers, transformer_weights=weights)
