"""Pure-NLP Vietnamese text preprocessing pipeline for UIT-ViSFD ABSA.

Stages (all individually toggleable for clean ablation studies):
1. Unicode NFC normalization + whitespace/newline cleanup.
2. Vietnamese tone placement normalization (old-style -> new-style, e.g. 'hoà' -> 'hòa',
   respecting 'qu-' and 'gi-' phonological rules so 'quỷ' / 'gì' are never corrupted).
3. Emoji and ASCII emoticon sentiment token mapping ('👍' -> 'emoji_pos', '😡' -> 'emoji_neg').
4. Elongated character collapsing ('đẹpppppp' -> 'đẹp', 'quáaaa' -> 'quá', 'okkkk' -> 'ok')
   while preserving valid double consonants/digits like '100', '5000', '2020'.
5. Domain-curated Vietnamese smartphone review teencode normalization (~170+ entries,
   boundary-safe so units/specs like '500k', '4k', '5000mah', 'a50' are never mangled).
6. Optional lowercasing (defaults to False to preserve case signals for PhoBERT / brand names).
7. Vietnamese word segmentation via `pyvi.ViTokenizer.tokenize` producing underscore
   compounds ('màn_hình', 'điện_thoại', 'nhân_viên') required by PhoBERT.
"""

from __future__ import annotations

import re
import unicodedata
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.data.teencode import (
    CONTRAST_CUES,
    EMOJI_SENTIMENT_MAP,
    EMOTICON_SENTIMENT_MAP,
    MULTIWORD_TEENCODE_MAP,
    NEGATION_CUES,
    TEENCODE_DICT,
)

# ---------------------------------------------------------------------------
# Vietnamese Tone Placement Normalization (Old-style -> New-style)
# E.g., hoà -> hòa, thuỷ -> thủy, khoẻ -> khỏe, toà -> tòa
# Carefully guards against 'qu-' (quà, quý, quỷ stay intact!).
# ---------------------------------------------------------------------------
_TONE_PAIRS: List[Tuple[str, str]] = [
    # oa
    ("oà", "òa"), ("oá", "óa"), ("oả", "ỏa"), ("oã", "õa"), ("oạ", "ọa"),
    ("Oà", "Òa"), ("Oá", "Óa"), ("Oả", "Ỏa"), ("Oã", "Õa"), ("Oạ", "Ọa"),
    ("OÀ", "ÒA"), ("OÁ", "ÓA"), ("OẢ", "ỎA"), ("OÃ", "ÕA"), ("OẠ", "ỌA"),
    # oe
    ("oè", "òe"), ("oé", "óe"), ("oẻ", "ỏe"), ("oẽ", "õe"), ("oẹ", "ọe"),
    ("Oè", "Òe"), ("Oé", "Óe"), ("Oẻ", "Ỏe"), ("Oẽ", "Õe"), ("Oẹ", "Ọe"),
    ("OÈ", "ÒE"), ("OÉ", "ÓE"), ("OẺ", "ỎE"), ("OẼ", "ÕE"), ("OẸ", "ỌE"),
]

_UY_TONE_PAIRS: List[Tuple[str, str]] = [
    ("uỳ", "ùy"), ("uý", "úy"), ("uỷ", "ủy"), ("uỹ", "ũy"), ("uỵ", "ụy"),
    ("Uỳ", "Ùy"), ("Uý", "Úy"), ("Uỷ", "Ủy"), ("Uỹ", "Ũy"), ("Uỵ", "Ụy"),
    ("UỲ", "ÙY"), ("UÝ", "ÚY"), ("UỶ", "ỦY"), ("UỸ", "ŨY"), ("UỴ", "ỤY"),
]

# Precompile tone regexes:
# Only normalize open syllables (not followed by a final consonant like 'oán', 'toàn', 'hoàng', 'quyền')
_VI_CONSONANT_NEXT = r"(?![a-zA-ZàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđĐ])"
_OA_OE_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(re.escape(old) + _VI_CONSONANT_NEXT), new)
    for old, new in _TONE_PAIRS
]
_UY_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"(?<![qQ])" + re.escape(old) + _VI_CONSONANT_NEXT), new)
    for old, new in _UY_TONE_PAIRS
]

# ---------------------------------------------------------------------------
# Precompiled Regexes for Normalization
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_CONTROL_WS_RE = re.compile(r"[\r\n\t\u00a0\u200b\ufeff]+")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")
# Collapse 3+ repeated alphabetic characters (or 2+ trailing identical letters on non-digits)
# Wait: in Vietnamese, no word has two identical adjacent letters (except rare foreign words like 'cool', 'good', 'app', 'free', 'oppo', 'google', 'wifi' -> 'pp', 'oo', 'ee' are 2 repeats).
# Collapsing 3+ identical letters -> 1 handles 'đẹpppp' -> 'đẹp', 'quáaaaa' -> 'quá', 'okkkk' -> 'ok', 'tốttttt' -> 'tốt', while preserving 'good', 'oppo', 'app', 'free', 'google', 'pin', '100'!
_ELONGATED_CHAR_RE = re.compile(r"([a-zA-ZÀ-ỹà-ỹ])\1{2,}", re.UNICODE)
# Also handle Vietnamese repeated accented vowels (e.g. 'quááá' -> 'quá')
_VI_TRAILING_DOUBLE_RE = re.compile(
    r"([àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ])\1+",
    re.UNICODE | re.IGNORECASE,
)
# Handle Telex/VNI elongation where an accented vowel is followed by its matching base vowel
# (e.g. 'quáaaaa' -> 'quá', 'tệeee' -> 'tệ', 'nhỏooo' -> 'nhỏ', 'xấuuu' -> 'xấu'),
# intentionally excluding 'ư/ừ/ứ/ử/ữ/ự + single u' to preserve valid words like 'cứu', 'lưu', 'bưu'.
_VI_ACCENTED_BASE_ELONG_PATTERNS: List[re.Pattern] = [
    re.compile(r"([àáảãạăằắẳẵặâầấẩẫậ])a+", re.UNICODE | re.IGNORECASE),
    re.compile(r"([èéẻẽẹêềếểễệ])e+", re.UNICODE | re.IGNORECASE),
    re.compile(r"([ìíỉĩị])i+", re.UNICODE | re.IGNORECASE),
    re.compile(r"([òóỏõọôồốổỗộơờớởỡợ])o+", re.UNICODE | re.IGNORECASE),
    re.compile(r"([ùúủũụ])u+", re.UNICODE | re.IGNORECASE),
    re.compile(r"([ỳýỷỹỵ])y+", re.UNICODE | re.IGNORECASE),
]
_REPEAT_PUNCT_RE = re.compile(r"([!?.]){2,}")

# Emoji regex (sorted longest first so skin-tone / variation selectors match completely)
_SORTED_EMOJIS = sorted(EMOJI_SENTIMENT_MAP.keys(), key=len, reverse=True)
_EMOJI_RE = re.compile("|".join(re.escape(e) for e in _SORTED_EMOJIS))

# Emoticon regex (matched when bordered by whitespace or start/end, so URLs/ratios like 10:30 aren't mangled)
_SORTED_EMOTICONS = sorted(EMOTICON_SENTIMENT_MAP.keys(), key=len, reverse=True)
_EMOTICON_RE = re.compile(
    r"(?:(?<=^)|(?<=\s))(" + "|".join(re.escape(e) for e in _SORTED_EMOTICONS) + r")(?=$|\s|[,.!?])"
)

# Multi-word teencode regex (case-insensitive, word-bounded)
_WORD_CHAR = r"0-9A-Za-zÀ-ỹà-ỹ_"
_SORTED_MULTIWORD = sorted(MULTIWORD_TEENCODE_MAP.keys(), key=len, reverse=True)
_MULTIWORD_RE = re.compile(
    rf"(?<![{_WORD_CHAR}])(" + "|".join(re.escape(k) for k in _SORTED_MULTIWORD) + rf")(?![{_WORD_CHAR}])",
    re.IGNORECASE | re.UNICODE,
)

# Token extraction for single-word teencode replacement (keeps punctuation & spaces intact)
_TOKEN_SPLIT_RE = re.compile(rf"([{_WORD_CHAR}]+)", re.UNICODE)

# Lazy singleton for pyvi.ViTokenizer
_VI_TOKENIZER = None


def _get_vi_tokenizer():
    global _VI_TOKENIZER
    if _VI_TOKENIZER is None:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"pyvi(\.|$)")
            from pyvi import ViTokenizer

        _VI_TOKENIZER = ViTokenizer
    return _VI_TOKENIZER


@dataclass(frozen=True)
class PreprocessConfig:
    """Configurable switches for Vietnamese NLP preprocessing and ablations."""

    normalize_unicode: bool = True
    normalize_tone: bool = True
    collapse_elongated: bool = True
    map_emoji: bool = True
    normalize_teencode: bool = True
    lowercase: bool = False
    word_segment: bool = True


def normalize_unicode_nfc(text: str) -> str:
    """Normalize text to Unicode NFC and clean invisible/control whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = _URL_RE.sub(" ", text)
    text = _CONTROL_WS_RE.sub(" ", text)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def normalize_vietnamese_tone(text: str) -> str:
    """Normalize old-style Vietnamese tone placement to new-style (e.g., hoà -> hòa)."""
    if not text:
        return ""
    for pat, repl in _OA_OE_PATTERNS:
        text = pat.sub(repl, text)
    for pat, repl in _UY_PATTERNS:
        text = pat.sub(repl, text)
    return text


def map_emojis_to_tokens(text: str) -> str:
    """Replace sentiment-bearing emojis & emoticons with explicit tokens (emoji_pos/neg/neu)."""
    if not text:
        return ""
    text = _EMOJI_RE.sub(lambda m: f" {EMOJI_SENTIMENT_MAP[m.group(0)]} ", text)
    text = _EMOTICON_RE.sub(lambda m: f" {EMOTICON_SENTIMENT_MAP[m.group(1)]} ", text)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def collapse_elongated_chars(text: str) -> str:
    """Collapse expressive character elongations ('đẹpppppp' -> 'đẹp', 'quáaaa' -> 'quá')."""
    if not text:
        return ""
    text = _VI_TRAILING_DOUBLE_RE.sub(r"\1", text)
    text = _ELONGATED_CHAR_RE.sub(r"\1", text)
    for pat in _VI_ACCENTED_BASE_ELONG_PATTERNS:
        text = pat.sub(r"\1", text)
    text = _REPEAT_PUNCT_RE.sub(r"\1", text)
    return text


def normalize_teencode(text: str) -> str:
    """Apply multi-word and boundary-safe single-token domain teencode normalization."""
    if not text:
        return ""

    # 1. Multi-word domain expressions first
    text = _MULTIWORD_RE.sub(
        lambda m: MULTIWORD_TEENCODE_MAP[m.group(1).lower()],
        text,
    )

    # 2. Single-token substitution preserving punctuation and numbers/units
    parts = _TOKEN_SPLIT_RE.split(text)
    out: List[str] = []
    for idx, part in enumerate(parts):
        if not part:
            continue
        if idx % 2 == 1:
            # Isolated alphanumeric/Vietnamese token
            # Never touch tokens containing digits (e.g., 500k, 4k, 5000mah, a50, s10, 64gb)
            if any(ch.isdigit() for ch in part):
                out.append(part)
                continue
            low = part.lower()
            if low in TEENCODE_DICT:
                repl = TEENCODE_DICT[low]
                # Preserve sentence-initial / Title case if original was capitalized
                if part[0].isupper() and not part.isupper() and repl:
                    repl = repl[0].upper() + repl[1:]
                out.append(repl)
            else:
                out.append(part)
        else:
            out.append(part)

    return _MULTI_SPACE_RE.sub(" ", "".join(out)).strip()


def segment_vietnamese_words(text: str) -> str:
    """Segment Vietnamese compound words with underscores via pyvi (required by PhoBERT).

    Protects special sentiment tokens (`emoji_pos`, `emoji_neg`, `emoji_neu`) so they
    stay intact as single tokens.
    """
    if not text:
        return ""
    tokenizer = _get_vi_tokenizer()
    segmented = tokenizer.tokenize(text)
    # Restore any split special tokens if pyvi separated underscores
    segmented = segmented.replace("emoji _ pos", "emoji_pos")
    segmented = segmented.replace("emoji _ neg", "emoji_neg")
    segmented = segmented.replace("emoji _ neu", "emoji_neu")
    return _MULTI_SPACE_RE.sub(" ", segmented).strip()


def preprocess_text(
    text: str,
    *,
    normalize_teencode_flag: Optional[bool] = None,
    normalize_teencode: bool = True,
    word_segment: bool = True,
    map_emoji: bool = True,
    lowercase: bool = False,
    normalize_tone: bool = True,
    collapse_elongated: bool = True,
) -> str:
    """Run the configurable pure-NLP Vietnamese preprocessing pipeline.

    Args:
        text: Raw Vietnamese review string.
        normalize_teencode: Apply smartphone-review teencode & slang normalization.
        word_segment: Apply pyvi Vietnamese word segmentation (underscore compounds).
        map_emoji: Map sentiment emojis/emoticons to `emoji_pos`/`emoji_neg`/`emoji_neu`.
        lowercase: Convert output to lowercase (False recommended for PhoBERT).
        normalize_tone: Normalize old-style Vietnamese tone marks to new-style.
        collapse_elongated: Collapse elongated characters ('đẹppppp' -> 'đẹp').

    Returns:
        Preprocessed string ready for Classical ML, BiLSTM, or PhoBERT/ViT5.
    """
    use_teencode = normalize_teencode if normalize_teencode_flag is None else normalize_teencode_flag

    s = normalize_unicode_nfc(text)
    if not s:
        return ""

    if normalize_tone:
        s = normalize_vietnamese_tone(s)

    if map_emoji:
        s = map_emojis_to_tokens(s)

    if collapse_elongated:
        s = collapse_elongated_chars(s)

    if use_teencode:
        s = _apply_teencode(s)

    if lowercase:
        s = s.lower()

    if word_segment:
        s = segment_vietnamese_words(s)

    return _MULTI_SPACE_RE.sub(" ", s).strip()


# Alias internal call so parameter name `normalize_teencode` does not shadow function
_apply_teencode = normalize_teencode


def preprocess_pair(
    text: str,
    *,
    normalize_teencode: bool = True,
    map_emoji: bool = True,
    lowercase: bool = False,
) -> Dict[str, str]:
    """Return both `text_norm` (unsegmented) and `text_segmented` (pyvi underscored)."""
    text_norm = preprocess_text(
        text,
        normalize_teencode=normalize_teencode,
        word_segment=False,
        map_emoji=map_emoji,
        lowercase=lowercase,
    )
    text_segmented = segment_vietnamese_words(text_norm) if text_norm else ""
    return {
        "text_norm": text_norm,
        "text_segmented": text_segmented,
    }


def detect_teencode_hits(text: str) -> List[str]:
    """Return list of genuine teencode/slang keys matched in a raw Vietnamese review (for EDA)."""
    s = normalize_unicode_nfc(text)
    hits: List[str] = []
    for m in _MULTIWORD_RE.finditer(s):
        src = m.group(1).lower()
        if MULTIWORD_TEENCODE_MAP.get(src, src) != src:
            hits.append(src)
    for idx, part in enumerate(_TOKEN_SPLIT_RE.split(s)):
        if idx % 2 == 1 and part and not any(ch.isdigit() for ch in part):
            low = part.lower()
            if low in TEENCODE_DICT and TEENCODE_DICT[low] != low:
                hits.append(low)
    return hits


def detect_teencode_replacements(text: str) -> List[Dict[str, str]]:
    """Return list of `{"source": raw_term, "target": normalized_term}` pairs detected."""
    s = normalize_unicode_nfc(text)
    seen = set()
    pairs: List[Dict[str, str]] = []
    for m in _MULTIWORD_RE.finditer(s):
        src = m.group(1).lower()
        tgt = MULTIWORD_TEENCODE_MAP[src]
        if src != tgt and (src, tgt) not in seen:
            seen.add((src, tgt))
            pairs.append({"source": src, "target": tgt})
    for idx, part in enumerate(_TOKEN_SPLIT_RE.split(s)):
        if idx % 2 == 1 and part and not any(ch.isdigit() for ch in part):
            low = part.lower()
            if low in TEENCODE_DICT and TEENCODE_DICT[low] != low:
                tgt = TEENCODE_DICT[low]
                if (low, tgt) not in seen:
                    seen.add((low, tgt))
                    pairs.append({"source": low, "target": tgt})
    return pairs


def _build_cue_pattern(cues: List[str]) -> re.Pattern:
    sorted_cues = sorted(set(cues), key=len, reverse=True)
    return re.compile(
        rf"(?<![{_WORD_CHAR}])(" + "|".join(re.escape(c) for c in sorted_cues) + rf")(?![{_WORD_CHAR}])",
        re.IGNORECASE | re.UNICODE,
    )


_CONTRAST_MARKER_RE = _build_cue_pattern(CONTRAST_CUES)
_NEGATION_MARKER_RE = _build_cue_pattern(NEGATION_CUES)


def detect_contrast_markers(text: str) -> List[str]:
    """Return unique Vietnamese contrast/discourse markers found in text."""
    s = normalize_unicode_nfc(text)
    seen: List[str] = []
    for m in _CONTRAST_MARKER_RE.finditer(s):
        tok = m.group(1).lower()
        if tok not in seen:
            seen.append(tok)
    return seen


def detect_negation_markers(text: str) -> List[str]:
    """Return unique Vietnamese negation markers found in text."""
    s = normalize_unicode_nfc(text)
    seen: List[str] = []
    for m in _NEGATION_MARKER_RE.finditer(s):
        tok = m.group(1).lower()
        if tok not in seen:
            seen.append(tok)
    return seen


class VietnamesePreprocessor:
    """Configurable pure-NLP Vietnamese preprocessor for UIT-ViSFD ABSA.

    Provides both callable/method preprocessing for all model tiers and
    detailed step-by-step tracing for ablation studies and the Demo UI.
    """

    def __init__(
        self,
        *,
        normalize_teencode: bool = True,
        word_segment: bool = True,
        map_emoji: bool = True,
        lowercase: bool = False,
        normalize_tone: bool = True,
        collapse_elongated: bool = True,
    ) -> None:
        self.normalize_teencode = normalize_teencode
        self.word_segment = word_segment
        self.map_emoji = map_emoji
        self.lowercase = lowercase
        self.normalize_tone = normalize_tone
        self.collapse_elongated = collapse_elongated

    def normalize(self, text: str) -> str:
        """Run normalization stages without word segmentation."""
        return preprocess_text(
            text,
            normalize_teencode=self.normalize_teencode,
            word_segment=False,
            map_emoji=self.map_emoji,
            lowercase=self.lowercase,
            normalize_tone=self.normalize_tone,
            collapse_elongated=self.collapse_elongated,
        )

    def segment(self, text: str) -> str:
        """Apply Vietnamese word segmentation (`pyvi.ViTokenizer`)."""
        return segment_vietnamese_words(text)

    def preprocess(self, text: str) -> str:
        """Run the full configured preprocessing pipeline."""
        return preprocess_text(
            text,
            normalize_teencode=self.normalize_teencode,
            word_segment=self.word_segment,
            map_emoji=self.map_emoji,
            lowercase=self.lowercase,
            normalize_tone=self.normalize_tone,
            collapse_elongated=self.collapse_elongated,
        )

    def __call__(self, text: str) -> str:
        return self.preprocess(text)

    def process_pair(self, text: str) -> Dict[str, str]:
        """Return both `text_norm` and `text_segmented`."""
        text_norm = self.normalize(text)
        text_segmented = self.segment(text_norm) if (self.word_segment and text_norm) else text_norm
        return {
            "text_norm": text_norm,
            "text_segmented": text_segmented,
        }

    def trace(self, text: str) -> Dict[str, object]:
        """Return step-by-step preprocessing trace and detected linguistic cues."""
        raw = "" if text is None else str(text)
        step_unicode = normalize_unicode_nfc(raw)
        step_tone = normalize_vietnamese_tone(step_unicode) if self.normalize_tone else step_unicode
        step_emoji = map_emojis_to_tokens(step_tone) if self.map_emoji else step_tone
        step_elong = collapse_elongated_chars(step_emoji) if self.collapse_elongated else step_emoji
        teencode_repls = detect_teencode_replacements(step_elong)
        step_teencode = _apply_teencode(step_elong) if self.normalize_teencode else step_elong
        normalized = step_teencode.lower() if self.lowercase else step_teencode
        word_segmented = self.segment(normalized) if (self.word_segment and normalized) else normalized

        return {
            "raw": raw,
            "unicode_tone_normalized": step_tone,
            "emoji_mapped": step_emoji,
            "elongation_collapsed": step_elong,
            "normalized": normalized,
            "text_norm": normalized,
            "word_segmented": word_segmented,
            "text_segmented": word_segmented,
            "detected_teencode": teencode_repls,
            "detected_contrast_markers": detect_contrast_markers(normalized),
            "detected_negation_markers": detect_negation_markers(normalized),
        }

