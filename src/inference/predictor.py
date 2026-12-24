"""Unified 3-Tier Inference & Interpretability Engine for Vietnamese ABSA (UIT-ViSFD).

Supports lazy loading of checkpoints under ``outputs/models/`` across:
- Tier 1 (Classical Pure-NLP): ``classical_svm``, ``classical_logreg``
- Tier 2 (Deep Sequence NLP): ``bilstm_attention`` (and optional ``bilstm_maxpool``)
- Tier 3 (Pre-trained Vietnamese Transformer): ``phobert_multitask`` (and optional
  ``phobert_vanilla``, ``vit5_seq2seq``)

Missing or in-progress checkpoints are handled gracefully without crashing.
"""

from __future__ import annotations

import inspect
import logging
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared Contract Constants (import from src.config when available)
# ---------------------------------------------------------------------------
_FALLBACK_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_FALLBACK_ASPECTS = [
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
_FALLBACK_LABEL_TO_ID = {"None": 0, "Negative": 1, "Neutral": 2, "Positive": 3}
_FALLBACK_ID_TO_LABEL = {0: "None", 1: "Negative", 2: "Neutral", 3: "Positive"}

try:
    from src.config import (  # type: ignore
        ASPECTS,
        ID_TO_LABEL,
        LABEL_TO_ID,
        METRICS_DIR,
        MODELS_DIR,
        PROJECT_ROOT,
    )
except Exception:
    PROJECT_ROOT = _FALLBACK_PROJECT_ROOT
    MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
    METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
    ASPECTS = list(_FALLBACK_ASPECTS)
    LABEL_TO_ID = dict(_FALLBACK_LABEL_TO_ID)
    ID_TO_LABEL = dict(_FALLBACK_ID_TO_LABEL)


# ---------------------------------------------------------------------------
# Linguistic Marker Lexicons for Preprocessing Inspection
# ---------------------------------------------------------------------------
CONTRAST_MARKERS: Tuple[str, ...] = (
    "nhưng mà",
    "tuy nhiên",
    "mặc dù",
    "dù vậy",
    "trái lại",
    "ngược lại",
    "cơ mà",
    "có điều",
    "chỉ tiếc",
    "tiếc là",
    "nhưng",
    "tuy",
    "song",
    "dù",
    "mà",
)

NEGATION_MARKERS: Tuple[str, ...] = (
    "không hề",
    "chẳng hề",
    "chưa hề",
    "không còn",
    "không phải",
    "không được",
    "không thể",
    "không",
    "chưa",
    "chẳng",
    "chả",
    "đừng",
)

FALLBACK_TEENCODE_MAP: Dict[str, str] = {
    "ko": "không",
    "k": "không",
    "kh": "không",
    "hk": "không",
    "hok": "không",
    "kg": "không",
    "dc": "được",
    "đc": "được",
    "đk": "được",
    "sp": "sản phẩm",
    "đt": "điện thoại",
    "dt": "điện thoại",
    "nv": "nhân viên",
    "tgdd": "thế giới di động",
    "bt": "bình thường",
    "bth": "bình thường",
    "ok": "tốt",
    "oke": "tốt",
    "okela": "tốt",
    "m": "mình",
    "mik": "mình",
    "mk": "mình",
    "j": "gì",
    "vs": "với",
    "cx": "cũng",
    "r": "rồi",
    "rùi": "rồi",
    "nhìu": "nhiều",
    "nhg": "nhưng",
    "nhưg": "nhưng",
    "cam": "camera",
    "sd": "sử dụng",
    "tgdđ": "thế giới di động",
    "đmx": "điện máy xanh",
}

FALLBACK_EMOJI_MAP: Dict[str, str] = {
    "👍": "emoji_pos",
    "😍": "emoji_pos",
    "❤️": "emoji_pos",
    "❤": "emoji_pos",
    "🥰": "emoji_pos",
    "😊": "emoji_pos",
    "😁": "emoji_pos",
    "🔥": "emoji_pos",
    "⭐": "emoji_pos",
    "🌟": "emoji_pos",
    "👌": "emoji_pos",
    "👏": "emoji_pos",
    "😡": "emoji_neg",
    "😠": "emoji_neg",
    "👎": "emoji_neg",
    "😭": "emoji_neg",
    "😢": "emoji_neg",
    "😞": "emoji_neg",
    "💔": "emoji_neg",
    "😤": "emoji_neg",
    "🤮": "emoji_neg",
    "😐": "emoji_neu",
    "🤔": "emoji_neu",
}


# ---------------------------------------------------------------------------
# Model Registry Metadata
# ---------------------------------------------------------------------------
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "classical_svm": {
        "tier": 1,
        "display_name": "Tier 1 · Classical SVM (2-Stage)",
        "short_name": "SVM 2-Stage",
        "architecture": "Word+Char TF-IDF + Linguistic Features + Calibrated LinearSVC",
        "subdir": "classical_svm",
        "family": "classical",
        "primary": True,
        "uses_segmented": True,
    },
    "classical_logreg": {
        "tier": 1,
        "display_name": "Tier 1 · Logistic Regression (2-Stage)",
        "short_name": "LogReg 2-Stage",
        "architecture": "Word+Char TF-IDF + Linguistic Features + Calibrated LogisticRegression",
        "subdir": "classical_logreg",
        "family": "classical",
        "primary": False,
        "uses_segmented": True,
    },
    "bilstm_attention": {
        "tier": 2,
        "display_name": "Tier 2 · BiLSTM + Aspect Attention",
        "short_name": "BiLSTM+Attn",
        "architecture": "Word+Char-CNN + 2-Layer BiLSTM + Self-Attn + Aspect Bahdanau Pooling",
        "subdir": "bilstm_attention",
        "family": "bilstm",
        "primary": True,
        "uses_segmented": True,
    },
    "bilstm_maxpool": {
        "tier": 2,
        "display_name": "Tier 2 · BiLSTM MaxPool (Ablation)",
        "short_name": "BiLSTM-MaxPool",
        "architecture": "2-Layer BiLSTM + Max/Mean Pooling (no Aspect Attention)",
        "subdir": "bilstm_maxpool",
        "family": "bilstm",
        "primary": False,
        "uses_segmented": True,
    },
    "phobert_multitask": {
        "tier": 3,
        "display_name": "Tier 3 · PhoBERT Multi-Task",
        "short_name": "PhoBERT-MT",
        "architecture": "vinai/phobert-base-v2 + Last-4 Layer Pool + Aspect Attention + Dual Heads",
        "subdir": "phobert_multitask",
        "family": "transformer",
        "primary": True,
        "uses_segmented": True,
    },
    "phobert_vanilla": {
        "tier": 3,
        "display_name": "Tier 3 · PhoBERT Vanilla (Ablation)",
        "short_name": "PhoBERT-Vanilla",
        "architecture": "vinai/phobert-base-v2 + CLS Single-Head 4-Class",
        "subdir": "phobert_vanilla",
        "family": "transformer",
        "primary": False,
        "uses_segmented": True,
    },
    "vit5_seq2seq": {
        "tier": 3,
        "display_name": "Tier 3 · ViT5 Seq2Seq (Generative)",
        "short_name": "ViT5-Seq2Seq",
        "architecture": "VietAI/vit5-base Generative Aspect-Polarity Serialization",
        "subdir": "vit5_seq2seq",
        "family": "seq2seq",
        "primary": False,
        "uses_segmented": False,
    },
}

DEFAULT_MODEL_ORDER: List[str] = [
    "classical_svm",
    "bilstm_attention",
    "phobert_multitask",
    "classical_logreg",
]


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------
def _to_python_scalar(val: Any) -> Any:
    """Convert numpy/torch scalars or arrays to plain JSON-serializable Python types."""
    if hasattr(val, "detach"):
        val = val.detach().cpu().numpy()
    if hasattr(val, "tolist"):
        return val.tolist()
    if isinstance(val, (list, tuple)):
        return [_to_python_scalar(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _to_python_scalar(v) for k, v in val.items()}
    if isinstance(val, (int, float, str, bool)) or val is None:
        return val
    try:
        return float(val)
    except Exception:
        return str(val)


def _normalize_probs(raw_probs: Any, predicted_id: int) -> List[float]:
    """Ensure probs is always a 4-float list [p_none, p_neg, p_neu, p_pos] summing to 1."""
    if isinstance(raw_probs, dict):
        ordered = [
            float(raw_probs.get("None", raw_probs.get(0, 0.0))),
            float(raw_probs.get("Negative", raw_probs.get(1, 0.0))),
            float(raw_probs.get("Neutral", raw_probs.get(2, 0.0))),
            float(raw_probs.get("Positive", raw_probs.get(3, 0.0))),
        ]
    elif raw_probs is not None:
        seq = _to_python_scalar(raw_probs)
        if isinstance(seq, list) and len(seq) == 4:
            ordered = [max(0.0, float(x)) for x in seq]
        else:
            ordered = [0.0, 0.0, 0.0, 0.0]
            if 0 <= predicted_id < 4:
                ordered[predicted_id] = 1.0
    else:
        ordered = [0.0, 0.0, 0.0, 0.0]
        if 0 <= predicted_id < 4:
            ordered[predicted_id] = 1.0

    total = sum(ordered)
    if total > 0:
        ordered = [round(x / total, 6) for x in ordered]
    elif 0 <= predicted_id < 4:
        ordered[predicted_id] = 1.0
    return ordered


def _normalize_attention_vector(weights: Sequence[Any], n_tokens: int) -> List[float]:
    """Normalize an attention vector to length ``n_tokens`` summing to 1.0."""
    if n_tokens <= 0:
        return []
    vals = [max(0.0, float(_to_python_scalar(w))) for w in weights]
    if len(vals) > n_tokens:
        vals = vals[:n_tokens]
    elif len(vals) < n_tokens:
        vals = vals + [0.0] * (n_tokens - len(vals))
    total = sum(vals)
    if total > 1e-12:
        return [round(v / total, 6) for v in vals]
    uniform = round(1.0 / n_tokens, 6)
    return [uniform] * n_tokens


def _coerce_label_id(label_or_id: Any) -> int:
    """Convert label name or numeric ID to canonical int in {0, 1, 2, 3}."""
    if isinstance(label_or_id, bool):
        return int(label_or_id)
    if isinstance(label_or_id, (int, float)):
        idx = int(label_or_id)
        return idx if idx in ID_TO_LABEL else 0
    if isinstance(label_or_id, str):
        cleaned = label_or_id.strip()
        if cleaned in LABEL_TO_ID:
            return LABEL_TO_ID[cleaned]
        low = cleaned.lower()
        for k, v in LABEL_TO_ID.items():
            if k.lower() == low:
                return v
    return 0


def _checkpoint_dir_ready(ckpt_dir: Path, family: str) -> Tuple[bool, str]:
    """Check whether a checkpoint directory exists and contains complete weight artifacts."""
    if not ckpt_dir.exists() or not ckpt_dir.is_dir():
        return False, f"Chưa có thư mục checkpoint: {ckpt_dir.name}"

    files = [p for p in ckpt_dir.iterdir() if p.is_file()]
    if not files:
        return False, f"Thư mục checkpoint rỗng (đang huấn luyện): {ckpt_dir.name}"

    names = {p.name.lower() for p in files}
    exts = {p.suffix.lower() for p in files}
    if family == "classical":
        if "model.joblib" in names or ".joblib" in exts or ".pkl" in exts:
            return True, "ok"
        return False, f"Chưa tìm thấy file model.joblib trong {ckpt_dir.name}"

    if family == "bilstm":
        if "model.pt" in names and "config.json" in names:
            return True, "ok"
        return False, f"Chưa đủ file model.pt & config.json trong {ckpt_dir.name}"

    if family == "transformer":
        if "model_weights.pt" in names and "absa_config.json" in names:
            return True, "ok"
        if (".pt" in exts or ".bin" in exts or ".safetensors" in exts) and (
            "absa_config.json" in names or "config.json" in names
        ):
            return True, "ok"
        return False, f"Chưa đủ file model_weights.pt & absa_config.json trong {ckpt_dir.name}"

    if family == "seq2seq":
        if ("absa_vit5_config.json" in names or "config.json" in names) and (
            ".safetensors" in exts or ".bin" in exts or ".pt" in exts
        ):
            return True, "ok"
        return False, f"Chưa đủ trọng số ViT5 trong {ckpt_dir.name}"

    return True, "ok"


def _detect_device(requested: Optional[str] = None) -> str:
    """Resolve PyTorch inference device safely."""
    if requested:
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# ---------------------------------------------------------------------------
# Unified Predictor
# ---------------------------------------------------------------------------
class UnifiedABSAPredictor:
    """Unified lazy-loading inference & interpretability engine across 3 ABSA tiers.

    Example:
        >>> predictor = UnifiedABSAPredictor()
        >>> res = predictor.predict_all("Pin trâu, màn đẹp nhưng camera chụp đêm quá tệ")
        >>> res["preprocessing"]["detected_contrast_markers"]
        ['nhưng']
    """

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        device: Optional[str] = None,
        lazy: bool = True,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else Path(MODELS_DIR)
        self._requested_device: Optional[str] = device
        self._resolved_device: Optional[str] = device
        self._loaded_models: Dict[str, Any] = {}
        self._load_errors: Dict[str, str] = {}
        self._teencode_dict, self._multiword_teencode = self._load_teencode_lexicons()
        self._emoji_dict, self._emoticon_dict = self._load_emoji_lexicons()

        if not lazy:
            for key in DEFAULT_MODEL_ORDER:
                self.get_model(key)

    @property
    def device(self) -> str:
        """Lazily resolve CUDA/CPU device to avoid eager torch cold-import overhead."""
        if self._resolved_device is None:
            self._resolved_device = _detect_device(self._requested_device)
        return self._resolved_device

    @property
    def device_label(self) -> str:
        """Non-blocking device label for UI badges before PyTorch models are loaded."""
        return self._resolved_device.upper() if self._resolved_device else "AUTO"

    # ------------------------------------------------------------------
    # Preprocessor & Lexicon Discovery
    # ------------------------------------------------------------------
    @staticmethod
    def _load_teencode_lexicons() -> Tuple[Dict[str, str], Dict[str, str]]:
        try:
            from src.data import teencode as tc_mod  # type: ignore

            single = getattr(tc_mod, "TEENCODE_DICT", None)
            multi = getattr(tc_mod, "MULTIWORD_TEENCODE_MAP", None)
            single_map = (
                {str(k).lower(): str(v) for k, v in single.items()}
                if isinstance(single, dict) and single
                else dict(FALLBACK_TEENCODE_MAP)
            )
            multi_map = (
                {str(k).lower(): str(v) for k, v in multi.items()}
                if isinstance(multi, dict)
                else {}
            )
            return single_map, multi_map
        except Exception:
            return dict(FALLBACK_TEENCODE_MAP), {}

    @staticmethod
    def _load_emoji_lexicons() -> Tuple[Dict[str, str], Dict[str, str]]:
        try:
            from src.data import teencode as tc_mod  # type: ignore

            emoji_map = getattr(tc_mod, "EMOJI_SENTIMENT_MAP", None)
            emoticon_map = getattr(tc_mod, "EMOTICON_SENTIMENT_MAP", None)
            e1 = (
                {str(k): str(v) for k, v in emoji_map.items()}
                if isinstance(emoji_map, dict) and emoji_map
                else dict(FALLBACK_EMOJI_MAP)
            )
            e2 = (
                {str(k): str(v) for k, v in emoticon_map.items()}
                if isinstance(emoticon_map, dict)
                else {}
            )
            return e1, e2
        except Exception:
            return dict(FALLBACK_EMOJI_MAP), {}

    def _run_project_preprocessor(
        self,
        raw: str,
    ) -> Optional[Tuple[str, str, str]]:
        """Invoke ``src.data.preprocess`` (class or functional API) to get 3 exact stages."""
        try:
            from src.data import preprocess as pp_mod  # type: ignore
        except Exception:
            return None

        # Prefer functional API exported by src/data/preprocess.py
        if hasattr(pp_mod, "preprocess_text") and callable(pp_mod.preprocess_text):
            unicode_clean = pp_mod.preprocess_text(
                raw,
                normalize_teencode=False,
                word_segment=False,
                map_emoji=False,
                lowercase=False,
                normalize_tone=True,
                collapse_elongated=True,
            )
            normalized = pp_mod.preprocess_text(
                raw,
                normalize_teencode=True,
                word_segment=False,
                map_emoji=True,
                lowercase=False,
                normalize_tone=True,
                collapse_elongated=True,
            )
            word_segmented = pp_mod.preprocess_text(
                raw,
                normalize_teencode=True,
                word_segment=True,
                map_emoji=True,
                lowercase=False,
                normalize_tone=True,
                collapse_elongated=True,
            )
            return unicode_clean, normalized, word_segmented

        # Fallback to VietnamesePreprocessor class if defined
        cls = getattr(pp_mod, "VietnamesePreprocessor", None)
        if cls is not None:
            sig = inspect.signature(cls.__init__)

            def _make(**kw: Any) -> Any:
                return cls(**{k: v for k, v in kw.items() if k in sig.parameters})

            def _call(inst: Any, text: str) -> str:
                for mname in ("preprocess", "process", "__call__"):
                    fn = getattr(inst, mname, None)
                    if callable(fn):
                        out = fn(text)
                        if isinstance(out, str):
                            return out
                        if isinstance(out, dict):
                            return str(
                                out.get("text_segmented")
                                or out.get("text_norm")
                                or out.get("text")
                                or text
                            )
                return text

            unicode_clean = _call(
                _make(normalize_teencode=False, word_segment=False, map_emoji=False, lowercase=False),
                raw,
            )
            normalized = _call(
                _make(normalize_teencode=True, word_segment=False, map_emoji=True, lowercase=False),
                raw,
            )
            word_segmented = _call(
                _make(normalize_teencode=True, word_segment=True, map_emoji=True, lowercase=False),
                raw,
            )
            return unicode_clean, normalized, word_segmented

        return None

    @staticmethod
    def _fallback_normalize(
        text: str,
        teencode_dict: Dict[str, str],
        emoji_dict: Dict[str, str],
        apply_teencode: bool = True,
        apply_emoji: bool = True,
    ) -> str:
        """Lightweight pure-NLP Vietnamese fallback normalizer if src.data.preprocess is absent."""
        out = unicodedata.normalize("NFC", text or "").strip()
        out = re.sub(r"([a-zA-ZÀ-ỹà-ỹ])\1{2,}", r"\1", out, flags=re.UNICODE)
        if apply_emoji:
            for em, tok in emoji_dict.items():
                if em in out:
                    out = out.replace(em, f" {tok} ")
        if apply_teencode:
            parts = re.split(r"([0-9A-Za-zÀ-ỹà-ỹ_]+)", out)
            rebuilt = []
            for idx, part in enumerate(parts):
                if idx % 2 == 1 and part and not any(ch.isdigit() for ch in part):
                    low = part.lower()
                    rebuilt.append(teencode_dict.get(low, part))
                else:
                    rebuilt.append(part)
            out = "".join(rebuilt)
        return re.sub(r"\s+", " ", out).strip()

    @staticmethod
    def _fallback_word_segment(text: str) -> str:
        if not text:
            return ""
        try:
            from pyvi import ViTokenizer  # type: ignore

            seg = ViTokenizer.tokenize(text)
            seg = seg.replace("emoji _ pos", "emoji_pos")
            seg = seg.replace("emoji _ neg", "emoji_neg")
            seg = seg.replace("emoji _ neu", "emoji_neu")
            return seg
        except Exception:
            return text

    def trace_preprocessing(self, raw_text: str) -> Dict[str, Any]:
        """Run step-by-step pure-NLP Vietnamese preprocessing and inspect linguistic features."""
        t0 = time.perf_counter()
        raw = (raw_text or "").strip()

        # 1. Detect elongations on raw text
        detected_elongations: List[Dict[str, str]] = []
        seen_elong: set[str] = set()
        for match in re.finditer(
            r"\b[0-9A-Za-zÀ-ỹà-ỹ]*([a-zA-ZÀ-ỹà-ỹ])\1{2,}[0-9A-Za-zÀ-ỹà-ỹ]*\b",
            raw,
            flags=re.UNICODE,
        ):
            orig = match.group(0)
            collapsed = re.sub(r"([a-zA-ZÀ-ỹà-ỹ])\1{2,}", r"\1", orig, flags=re.UNICODE)
            key = orig.lower()
            if key not in seen_elong and collapsed.lower() != key:
                seen_elong.add(key)
                detected_elongations.append({"original": orig, "collapsed": collapsed})

        # 2. Detect emojis & ASCII emoticons on raw text
        detected_emojis: List[Dict[str, str]] = []
        seen_emoji: set[str] = set()
        for em in sorted(self._emoji_dict.keys(), key=len, reverse=True):
            if em in raw and em not in seen_emoji:
                seen_emoji.add(em)
                detected_emojis.append({"emoji": em, "token": self._emoji_dict[em]})
        for emo in sorted(self._emoticon_dict.keys(), key=len, reverse=True):
            pat = rf"(?:^|\s){re.escape(emo)}(?=$|\s|[,.!?])"
            if re.search(pat, raw) and emo not in seen_emoji:
                seen_emoji.add(emo)
                detected_emojis.append({"emoji": emo, "token": self._emoticon_dict[emo]})

        # 3. Detect multi-word + single-token teencode on unicode/elongation-normalized text
        nfc_text = unicodedata.normalize("NFC", raw)
        de_elong_text = re.sub(r"([a-zA-ZÀ-ỹà-ỹ])\1{2,}", r"\1", nfc_text, flags=re.UNICODE)
        detected_teencode: List[Dict[str, str]] = []
        seen_tc: set[str] = set()
        for mw in sorted(self._multiword_teencode.keys(), key=len, reverse=True):
            pat = rf"(?<![0-9A-Za-zÀ-ỹà-ỹ_]){re.escape(mw)}(?![0-9A-Za-zÀ-ỹà-ỹ_])"
            m = re.search(pat, de_elong_text, flags=re.IGNORECASE | re.UNICODE)
            if m and mw not in seen_tc:
                repl = self._multiword_teencode[mw]
                if mw != repl.lower():
                    seen_tc.add(mw)
                    detected_teencode.append({"original": m.group(0), "normalized": repl})

        for tok in re.findall(r"[0-9A-Za-zÀ-ỹà-ỹ_]+", de_elong_text, flags=re.UNICODE):
            if any(ch.isdigit() for ch in tok):
                continue
            low = tok.lower()
            if low in self._teencode_dict and low not in seen_tc:
                norm_val = self._teencode_dict[low]
                if low != norm_val.lower():
                    seen_tc.add(low)
                    detected_teencode.append({"original": tok, "normalized": norm_val})

        # 4. Run actual pipeline stages via src.data.preprocess (or fallback)
        stages = self._run_project_preprocessor(raw)
        if stages is not None:
            unicode_clean, normalized, word_segmented = stages
        else:
            unicode_clean = self._fallback_normalize(
                raw, self._teencode_dict, self._emoji_dict, apply_teencode=False, apply_emoji=False
            )
            normalized = self._fallback_normalize(
                raw, self._teencode_dict, self._emoji_dict, apply_teencode=True, apply_emoji=True
            )
            word_segmented = self._fallback_word_segment(normalized)

        # 5. Detect contrasting & negation markers on normalized text
        norm_lower = f" {normalized.lower()} "
        detected_contrast: List[str] = []
        for marker in CONTRAST_MARKERS:
            pattern = rf"(?<!\w){re.escape(marker)}(?!\w)"
            if re.search(pattern, norm_lower, flags=re.UNICODE):
                if not any(marker in existing and marker != existing for existing in detected_contrast):
                    detected_contrast.append(marker)

        detected_negation: List[str] = []
        for marker in NEGATION_MARKERS:
            pattern = rf"(?<!\w){re.escape(marker)}(?!\w)"
            if re.search(pattern, norm_lower, flags=re.UNICODE):
                if not any(marker in existing and marker != existing for existing in detected_negation):
                    detected_negation.append(marker)

        tokens = word_segmented.split() if word_segmented else []
        compound_tokens = [tok for tok in tokens if "_" in tok and not tok.startswith("emoji_")]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        steps = [
            {
                "stage": "raw",
                "title": "1. Văn bản gốc (Raw Input)",
                "text": raw,
                "changed": False,
                "notes": f"{len(raw.split())} từ trắng · {len(raw)} ký tự",
            },
            {
                "stage": "unicode_clean",
                "title": "2. Chuẩn hóa Unicode NFC, Thanh điệu & Kéo dài chữ",
                "text": unicode_clean,
                "changed": unicode_clean != raw,
                "notes": (
                    f"Rút gọn {len(detected_elongations)} từ kéo dài"
                    if detected_elongations
                    else "Đã chuẩn hóa Unicode NFC & dấu thanh tiếng Việt"
                ),
            },
            {
                "stage": "normalized",
                "title": "3. Chuẩn hóa Teencode, Tiếng lóng & Emoji",
                "text": normalized,
                "changed": normalized != unicode_clean,
                "notes": (
                    f"Phát hiện {len(detected_teencode)} teencode, {len(detected_emojis)} emoji"
                    if (detected_teencode or detected_emojis)
                    else "Không có teencode/emoji cần thay thế"
                ),
            },
            {
                "stage": "word_segmented",
                "title": "4. Tách từ ghép tiếng Việt (pyvi Word Segmentation)",
                "text": word_segmented,
                "changed": word_segmented != normalized,
                "notes": (
                    f"Tạo {len(compound_tokens)} từ ghép có dấu gạch dưới (vd: {', '.join(compound_tokens[:4])})"
                    if compound_tokens
                    else f"{len(tokens)} token đầu vào cho PhoBERT / BiLSTM / TF-IDF"
                ),
            },
        ]

        return {
            "raw": raw,
            "unicode_clean": unicode_clean,
            "normalized": normalized,
            "word_segmented": word_segmented,
            "tokens": tokens,
            "compound_tokens": compound_tokens,
            "detected_teencode": detected_teencode,
            "detected_contrast_markers": detected_contrast,
            "detected_negation_markers": detected_negation,
            "detected_elongations": detected_elongations,
            "detected_emojis": detected_emojis,
            "steps": steps,
            "latency_ms": latency_ms,
        }

    # ------------------------------------------------------------------
    # Model Discovery & Lazy Checkpoint Loading
    # ------------------------------------------------------------------
    def available_models(self) -> Dict[str, Dict[str, Any]]:
        """Inspect ``outputs/models/`` and return availability status for all registered models."""
        status_map: Dict[str, Dict[str, Any]] = {}
        for key, meta in MODEL_REGISTRY.items():
            ckpt_dir = self.models_dir / meta["subdir"]
            ready, reason = _checkpoint_dir_ready(ckpt_dir, meta["family"])
            status_map[key] = {
                **meta,
                "model_key": key,
                "checkpoint_dir": str(ckpt_dir),
                "exists": ready,
                "loaded": key in self._loaded_models,
                "error": self._load_errors.get(key) or (None if ready else reason),
            }
        return status_map

    def reload_available_models(self) -> Dict[str, Dict[str, Any]]:
        """Clear cached errors so newly trained checkpoints can be lazily loaded."""
        self._load_errors.clear()
        return self.available_models()

    def _load_classical(self, ckpt_dir: Path) -> Any:
        from src.models.classical import model as classical_mod  # type: ignore

        cls = getattr(classical_mod, "ClassicalABSAModel", None)
        if cls is not None and hasattr(cls, "load"):
            return cls.load(ckpt_dir)
        load_fn = getattr(classical_mod, "load_model", None) or getattr(
            classical_mod, "load_checkpoint", None
        )
        if callable(load_fn):
            return load_fn(ckpt_dir)
        raise RuntimeError("ClassicalABSAModel.load() not found in src.models.classical.model")

    def _load_bilstm(self, ckpt_dir: Path) -> Any:
        from src.models.bilstm import model as bilstm_mod  # type: ignore

        for fn_name in ("load_checkpoint", "load_model"):
            fn = getattr(bilstm_mod, fn_name, None)
            if callable(fn):
                return self._call_with_optional_device(fn, ckpt_dir)

        for cls_name in ("AspectAwareBiLSTMAttention", "BiLSTMMaxPool"):
            cls = getattr(bilstm_mod, cls_name, None)
            if cls is not None and hasattr(cls, "load_checkpoint"):
                return self._call_with_optional_device(cls.load_checkpoint, ckpt_dir)

        raise RuntimeError("No BiLSTM checkpoint loader found in src.models.bilstm.model")

    def _load_transformer(self, ckpt_dir: Path) -> Any:
        from src.models.transformer import model as tf_mod  # type: ignore

        cls = getattr(tf_mod, "PhoBERTMultiTaskABSA", None)
        if cls is not None and hasattr(cls, "load_checkpoint"):
            return self._call_with_optional_device(cls.load_checkpoint, ckpt_dir)

        for fn_name in ("load_checkpoint", "load_model"):
            fn = getattr(tf_mod, fn_name, None)
            if callable(fn):
                return self._call_with_optional_device(fn, ckpt_dir)

        raise RuntimeError("No PhoBERT checkpoint loader found in src.models.transformer.model")

    def _load_seq2seq(self, ckpt_dir: Path) -> Any:
        from src.models.transformer import seq2seq_vit5 as vit5_mod  # type: ignore

        cls = getattr(vit5_mod, "ViT5Seq2SeqABSA", None)
        if cls is not None and hasattr(cls, "load_checkpoint"):
            return self._call_with_optional_device(cls.load_checkpoint, ckpt_dir)

        raise RuntimeError("No ViT5 checkpoint loader found in src.models.transformer.seq2seq_vit5")

    def _call_with_optional_device(self, loader_fn: Callable[..., Any], ckpt_dir: Path) -> Any:
        sig = inspect.signature(loader_fn)
        if "device" in sig.parameters:
            return loader_fn(ckpt_dir, device=self.device)
        return loader_fn(ckpt_dir)

    def get_model(self, model_key: str) -> Tuple[Optional[Any], Optional[str]]:
        """Lazily load and cache a model checkpoint. Returns ``(model_or_none, error_or_none)``."""
        if model_key in self._loaded_models:
            return self._loaded_models[model_key], None

        meta = MODEL_REGISTRY.get(model_key)
        if meta is None:
            return None, f"Model key không hợp lệ: {model_key}"

        ckpt_dir = self.models_dir / meta["subdir"]
        ready, reason = _checkpoint_dir_ready(ckpt_dir, meta["family"])
        if not ready:
            self._load_errors[model_key] = reason
            return None, reason

        try:
            family = meta["family"]
            if family == "classical":
                loaded = self._load_classical(ckpt_dir)
            elif family == "bilstm":
                loaded = self._load_bilstm(ckpt_dir)
            elif family == "transformer":
                loaded = self._load_transformer(ckpt_dir)
            elif family == "seq2seq":
                loaded = self._load_seq2seq(ckpt_dir)
            else:
                raise RuntimeError(f"Unsupported model family: {family}")

            self._loaded_models[model_key] = loaded
            self._load_errors.pop(model_key, None)
            return loaded, None
        except Exception as exc:
            err_msg = f"Lỗi tải checkpoint `{model_key}`: {type(exc).__name__}: {exc}"
            logger.warning(err_msg)
            self._load_errors[model_key] = err_msg
            return None, err_msg

    # ------------------------------------------------------------------
    # Unified Per-Model Inference & Interpretability Adapters
    # ------------------------------------------------------------------
    def _empty_result(
        self,
        model_key: str,
        status: str,
        error: str,
    ) -> Dict[str, Any]:
        meta = MODEL_REGISTRY.get(
            model_key,
            {"tier": 0, "display_name": model_key, "short_name": model_key, "architecture": ""},
        )
        return {
            "model_key": model_key,
            "display_name": meta["display_name"],
            "short_name": meta["short_name"],
            "tier": meta["tier"],
            "architecture": meta["architecture"],
            "status": status,
            "error": error,
            "latency_ms": 0.0,
            "predictions": {
                aspect: {
                    "label": "None",
                    "label_id": 0,
                    "confidence": 0.0,
                    "probs": [1.0, 0.0, 0.0, 0.0],
                }
                for aspect in ASPECTS
            },
            "active_aspects": [],
            "label_vector": [0] * len(ASPECTS),
            "interpretability": {
                "type": "none",
                "tokens": [],
                "attention_weights": {},
                "top_features": {},
                "has_learned_attention": False,
            },
        }

    def _standardize_predictions(
        self,
        raw_preds: Dict[str, Any],
    ) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], List[int]]:
        """Normalize heterogeneous aspect prediction dicts to the shared contract."""
        standardized: Dict[str, Dict[str, Any]] = {}
        active_aspects: List[Dict[str, Any]] = []
        label_vector: List[int] = []

        for aspect in ASPECTS:
            entry = raw_preds.get(aspect, {})
            if isinstance(entry, dict):
                if "label_id" in entry:
                    label_id = _coerce_label_id(entry["label_id"])
                elif "label" in entry:
                    label_id = _coerce_label_id(entry["label"])
                elif "polarity" in entry:
                    label_id = _coerce_label_id(entry["polarity"])
                else:
                    label_id = 0
                raw_p = (
                    entry.get("prob_vector")
                    if entry.get("prob_vector") is not None
                    else entry.get("probs") or entry.get("probabilities")
                )
                probs = _normalize_probs(raw_p, label_id)
                conf_raw = entry.get("confidence", entry.get("score"))
                confidence = (
                    float(_to_python_scalar(conf_raw))
                    if conf_raw is not None
                    else float(probs[label_id])
                )
            else:
                label_id = _coerce_label_id(entry)
                probs = _normalize_probs(None, label_id)
                confidence = float(probs[label_id])

            confidence = round(max(0.0, min(1.0, confidence)), 4)
            label_name = ID_TO_LABEL[label_id]
            standardized[aspect] = {
                "label": label_name,
                "label_id": label_id,
                "confidence": confidence,
                "probs": probs,
            }
            label_vector.append(label_id)
            if label_id > 0:
                active_aspects.append(
                    {
                        "aspect": aspect,
                        "label": label_name,
                        "label_id": label_id,
                        "confidence": confidence,
                        "probs": probs,
                    }
                )

        active_aspects.sort(key=lambda item: item["confidence"], reverse=True)
        return standardized, active_aspects, label_vector

    def _predict_classical(
        self,
        model: Any,
        model_key: str,
        prep: Dict[str, Any],
    ) -> Dict[str, Any]:
        # Match the exact text_field the classical checkpoint was trained on
        text_field = getattr(model, "text_field", "text_segmented")
        if text_field == "text":
            text_in = prep["raw"]
        elif text_field == "text_norm":
            text_in = prep["normalized"] or prep["raw"]
        else:
            text_in = prep["word_segmented"] or prep["normalized"] or prep["raw"]

        t0 = time.perf_counter()
        raw_preds: Dict[str, Any] = {}
        top_features: Dict[str, List[Dict[str, Any]]] = {}
        top_word_features: Dict[str, List[Dict[str, Any]]] = {}

        if hasattr(model, "explain") and callable(model.explain):
            sig = inspect.signature(model.explain)
            kw: Dict[str, Any] = {}
            if "top_k" in sig.parameters:
                kw["top_k"] = 10
            if "include_none" in sig.parameters:
                kw["include_none"] = True
            exp = model.explain(text_in, **kw)
            if isinstance(exp, dict):
                if isinstance(exp.get("predictions"), dict):
                    raw_preds = exp["predictions"]
                explanations = exp.get("explanations") or exp.get("top_features") or {}
                if isinstance(explanations, dict):
                    for asp, asp_exp in explanations.items():
                        if isinstance(asp_exp, dict) and "top_features" in asp_exp:
                            top_features[asp] = self._normalize_tfidf_features(
                                asp_exp.get("top_features", [])
                            )
                            top_word_features[asp] = self._normalize_tfidf_features(
                                asp_exp.get("top_word_features", [])
                            )
                        else:
                            top_features[asp] = self._normalize_tfidf_features(asp_exp)

        if not raw_preds and hasattr(model, "predict"):
            pred_out = model.predict([text_in])
            if isinstance(pred_out, tuple) and len(pred_out) >= 2:
                y_pred, y_prob = pred_out[0], pred_out[1]
                row_pred = _to_python_scalar(y_pred[0])
                row_prob = _to_python_scalar(y_prob[0]) if y_prob is not None else None
                for i, asp in enumerate(ASPECTS):
                    lbl = int(row_pred[i])
                    probs = row_prob[i] if row_prob is not None else None
                    raw_preds[asp] = {"label_id": lbl, "probs": probs}

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        standardized, active_aspects, label_vector = self._standardize_predictions(raw_preds)
        meta = MODEL_REGISTRY[model_key]
        return {
            "model_key": model_key,
            "display_name": meta["display_name"],
            "short_name": meta["short_name"],
            "tier": meta["tier"],
            "architecture": meta["architecture"],
            "status": "ok",
            "error": None,
            "latency_ms": latency_ms,
            "predictions": standardized,
            "active_aspects": active_aspects,
            "label_vector": label_vector,
            "interpretability": {
                "type": "tfidf_features",
                "tokens": prep["tokens"],
                "attention_weights": {},
                "top_features": top_features,
                "top_word_features": top_word_features,
                "has_learned_attention": False,
            },
        }

    @staticmethod
    def _normalize_tfidf_features(feats: Any) -> List[Dict[str, Any]]:
        """Normalize TF-IDF feature attribution entries into clean JSON dicts."""
        normalized: List[Dict[str, Any]] = []
        if not feats:
            return normalized
        if isinstance(feats, (list, tuple)):
            for item in feats:
                if isinstance(item, dict):
                    fname = (
                        item.get("feature")
                        or item.get("ngram")
                        or item.get("token")
                        or item.get("name")
                    )
                    weight = item.get("weight", item.get("contribution", item.get("score", 0.0)))
                    if fname is not None:
                        entry: Dict[str, Any] = {
                            "feature": str(fname),
                            "weight": round(float(_to_python_scalar(weight)), 5),
                        }
                        for extra_key in ("group", "ad_weight", "polarity_weight", "stage"):
                            if extra_key in item and item[extra_key] is not None:
                                val = item[extra_key]
                                entry[extra_key] = (
                                    round(float(_to_python_scalar(val)), 5)
                                    if extra_key.endswith("_weight")
                                    else str(val)
                                )
                        normalized.append(entry)
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    normalized.append(
                        {
                            "feature": str(item[0]),
                            "weight": round(float(_to_python_scalar(item[1])), 5),
                        }
                    )
        return normalized

    def _predict_neural_attention(
        self,
        model: Any,
        model_key: str,
        prep: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run BiLSTM or PhoBERT inference & extract per-aspect normalized token attention."""
        use_seg = getattr(model, "use_word_segment", MODEL_REGISTRY[model_key].get("uses_segmented", True))
        text_in = (
            (prep["word_segmented"] or prep["normalized"] or prep["raw"])
            if use_seg
            else (prep["normalized"] or prep["raw"])
        )
        preprocess_fn = lambda _t: {  # noqa: E731
            "text_norm": prep["normalized"] or prep["raw"],
            "text_segmented": prep["word_segmented"] or prep["normalized"] or prep["raw"],
        }
        t0 = time.perf_counter()

        exp: Dict[str, Any] = {}
        if hasattr(model, "explain") and callable(model.explain):
            sig = inspect.signature(model.explain)
            if "preprocess_fn" in sig.parameters:
                exp = model.explain(prep["raw"], preprocess_fn=preprocess_fn)
            else:
                exp = model.explain(text_in)
        elif hasattr(model, "predict") and callable(model.predict):
            pred_out = model.predict([text_in])
            if isinstance(pred_out, dict):
                row_pred = _to_python_scalar(pred_out["y_pred"][0])
                row_prob = (
                    _to_python_scalar(pred_out["y_prob"][0])
                    if pred_out.get("y_prob") is not None
                    else None
                )
            elif isinstance(pred_out, tuple) and len(pred_out) >= 2:
                row_pred = _to_python_scalar(pred_out[0][0])
                row_prob = _to_python_scalar(pred_out[1][0]) if pred_out[1] is not None else None
            else:
                row_pred = [0] * len(ASPECTS)
                row_prob = None
            exp = {
                "tokens": prep["tokens"],
                "predictions": {
                    asp: {
                        "label_id": int(row_pred[i]),
                        "probs": row_prob[i] if row_prob is not None else None,
                    }
                    for i, asp in enumerate(ASPECTS)
                },
                "attention_weights": {},
            }

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        raw_preds = exp.get("predictions", {}) if isinstance(exp, dict) else {}
        tokens_raw = exp.get("tokens", prep["tokens"]) if isinstance(exp, dict) else prep["tokens"]
        tokens = [str(tok) for tok in _to_python_scalar(tokens_raw)] if tokens_raw else list(prep["tokens"])

        attn_raw = exp.get("attention_weights", exp.get("attentions", {})) if isinstance(exp, dict) else {}
        attention_weights: Dict[str, List[float]] = {}
        if isinstance(attn_raw, dict):
            for asp, vec in attn_raw.items():
                if vec is not None:
                    attention_weights[asp] = _normalize_attention_vector(vec, len(tokens))

        has_learned_attn = bool(
            exp.get(
                "has_learned_attention",
                bool(attention_weights) and getattr(model, "mode", "multitask") != "vanilla",
            )
            if isinstance(exp, dict)
            else bool(attention_weights)
        )

        standardized, active_aspects, label_vector = self._standardize_predictions(raw_preds)
        meta = MODEL_REGISTRY[model_key]
        return {
            "model_key": model_key,
            "display_name": meta["display_name"],
            "short_name": meta["short_name"],
            "tier": meta["tier"],
            "architecture": meta["architecture"],
            "status": "ok",
            "error": None,
            "latency_ms": latency_ms,
            "predictions": standardized,
            "active_aspects": active_aspects,
            "label_vector": label_vector,
            "interpretability": {
                "type": "token_attention" if attention_weights else "none",
                "tokens": tokens,
                "attention_weights": attention_weights,
                "top_features": {},
                "has_learned_attention": has_learned_attn,
            },
        }

    def _predict_seq2seq(
        self,
        model: Any,
        model_key: str,
        prep: Dict[str, Any],
    ) -> Dict[str, Any]:
        text_in = prep["normalized"] or prep["raw"]
        t0 = time.perf_counter()
        raw_seq = None
        raw_preds: Dict[str, Any] = {}

        if hasattr(model, "explain") and callable(model.explain):
            out = model.explain(text_in)
            if isinstance(out, dict):
                raw_preds = out.get("predictions", {})
                raw_seq = out.get("generated_text") or out.get("raw_output")
        elif hasattr(model, "predict_batch") and callable(model.predict_batch):
            out = model.predict_batch([text_in], batch_size=1)
            y_pred = _to_python_scalar(out["y_pred"][0])
            raw_seq = out.get("generated_texts", [None])[0]
            for i, asp in enumerate(ASPECTS):
                raw_preds[asp] = {"label_id": int(y_pred[i])}

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        standardized, active_aspects, label_vector = self._standardize_predictions(raw_preds)
        meta = MODEL_REGISTRY[model_key]
        return {
            "model_key": model_key,
            "display_name": meta["display_name"],
            "short_name": meta["short_name"],
            "tier": meta["tier"],
            "architecture": meta["architecture"],
            "status": "ok",
            "error": None,
            "latency_ms": latency_ms,
            "predictions": standardized,
            "active_aspects": active_aspects,
            "label_vector": label_vector,
            "interpretability": {
                "type": "seq2seq",
                "tokens": prep["tokens"],
                "attention_weights": {},
                "top_features": {},
                "has_learned_attention": False,
                "raw_seq2seq_output": raw_seq,
            },
        }

    def predict_model(
        self,
        model_key: str,
        raw_text: str,
        preprocess_trace: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run inference for a single model key, never crashing on missing checkpoints."""
        prep = preprocess_trace if preprocess_trace is not None else self.trace_preprocessing(raw_text)
        model, err = self.get_model(model_key)
        if model is None:
            return self._empty_result(model_key, status="unavailable", error=err or "Model unavailable")

        meta = MODEL_REGISTRY[model_key]
        try:
            family = meta["family"]
            if family == "classical":
                return self._predict_classical(model, model_key, prep)
            if family in ("bilstm", "transformer"):
                return self._predict_neural_attention(model, model_key, prep)
            if family == "seq2seq":
                return self._predict_seq2seq(model, model_key, prep)
            return self._empty_result(model_key, status="error", error=f"Unknown family: {family}")
        except Exception as exc:
            err_msg = f"Lỗi suy luận `{model_key}`: {type(exc).__name__}: {exc}"
            logger.exception(err_msg)
            return self._empty_result(model_key, status="error", error=err_msg)

    def predict_all(
        self,
        raw_text: str,
        model_keys: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Run full preprocessing trace + multi-tier ABSA inference & interpretability.

        Args:
            raw_text: Raw Vietnamese smartphone review string.
            model_keys: Optional subset/ordering of registered model keys. Defaults to
                ``["classical_svm", "bilstm_attention", "phobert_multitask", "classical_logreg"]``.

        Returns:
            JSON-serializable dict with ``preprocessing``, ``models``, ``available_model_keys``,
            ``consensus``, and ``total_latency_ms``.
        """
        t_total = time.perf_counter()
        keys = list(model_keys) if model_keys is not None else list(DEFAULT_MODEL_ORDER)
        prep = self.trace_preprocessing(raw_text)

        models_out: Dict[str, Dict[str, Any]] = {}
        available_keys: List[str] = []

        if not prep["raw"]:
            for key in keys:
                models_out[key] = self._empty_result(
                    key, status="unavailable", error="Vui lòng nhập nội dung đánh giá tiếng Việt."
                )
        else:
            for key in keys:
                res = self.predict_model(key, raw_text, preprocess_trace=prep)
                models_out[key] = res
                if res["status"] == "ok":
                    available_keys.append(key)

        # Build cross-tier consensus & disagreement summary
        consensus: Dict[str, Dict[str, Any]] = {}
        for aspect in ASPECTS:
            votes: Dict[str, int] = {}
            per_model_labels: Dict[str, str] = {}
            for key in available_keys:
                lbl = models_out[key]["predictions"][aspect]["label"]
                per_model_labels[key] = lbl
                votes[lbl] = votes.get(lbl, 0) + 1
            active_votes = {k: v for k, v in votes.items() if k != "None"}
            unique_labels = set(per_model_labels.values())
            consensus[aspect] = {
                "per_model": per_model_labels,
                "any_active": bool(active_votes),
                "disagreement": len(unique_labels) > 1,
                "majority_label": (
                    max(votes.items(), key=lambda kv: kv[1])[0] if votes else "None"
                ),
            }

        return {
            "text": raw_text,
            "preprocessing": prep,
            "models": models_out,
            "available_model_keys": available_keys,
            "consensus": consensus,
            "total_latency_ms": round((time.perf_counter() - t_total) * 1000.0, 2),
        }
