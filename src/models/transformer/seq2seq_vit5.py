"""Tier 3 Generative Seq2Seq ABSA module using VietAI/vit5-base.

Provides:
- `serialize_labels`: Deterministic mapping from 10-aspect label vector to canonical
  Seq2Seq target string: `"BATTERY#Positive ; CAMERA#Negative ; SCREEN#Positive"` or `"NONE"`.
- `parse_seq2seq_output`: Deterministic, fault-tolerant parser converting generated
  Seq2Seq text back into a 10-element integer vector in `{0, 1, 2, 3}`.
- `format_seq2seq_input`: Prompt formatting for ViT5 encoder.
- `ViT5Seq2SeqABSA`: Complete PyTorch/Transformers training & beam-search inference wrapper
  with checkpoint save/load and hardware-aware memory optimization.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


def _ensure_valid_ca_bundle() -> None:
    try:
        import certifi

        ca_path = certifi.where()
    except Exception:
        ca_path = None
    for var in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE"):
        val = os.environ.get(var)
        if val and not os.path.exists(val):
            if ca_path and os.path.exists(ca_path):
                os.environ[var] = ca_path
            else:
                os.environ.pop(var, None)


_ensure_valid_ca_bundle()

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer

try:
    from src.config import ASPECTS, ID_TO_LABEL, LABEL_TO_ID, NUM_ASPECTS
except Exception:
    ASPECTS: List[str] = [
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
    NUM_ASPECTS: int = len(ASPECTS)
    LABEL_TO_ID: Dict[str, int] = {
        "None": 0,
        "Negative": 1,
        "Neutral": 2,
        "Positive": 3,
    }
    ID_TO_LABEL: Dict[int, str] = {
        0: "None",
        1: "Negative",
        2: "Neutral",
        3: "Positive",
    }


_POLARITY_ALIASES: Dict[str, int] = {
    "none": 0,
    "null": 0,
    "negative": 1,
    "neg": 1,
    "tiêu cực": 1,
    "tieu cuc": 1,
    "neutral": 2,
    "neu": 2,
    "trung lập": 2,
    "trung lap": 2,
    "trung tính": 2,
    "positive": 3,
    "pos": 3,
    "tích cực": 3,
    "tich cuc": 3,
}


def format_seq2seq_input(text: str) -> str:
    """Format normalized Vietnamese review text as ViT5 Seq2Seq ABSA prompt."""
    return f"absa: {str(text).strip()}"


def serialize_labels(
    label_vector: Sequence[int],
    aspects: Sequence[str] = ASPECTS,
) -> str:
    """Convert a 10-element label vector (`0..3`) into canonical ViT5 target string.

    Example:
        [3, 1, 0, 0, 0, 0, 0, 3, 0, 0]
        -> "BATTERY#Positive ; CAMERA#Negative ; SCREEN#Positive"
        [0, 0, ..., 0]
        -> "NONE"
    """
    if len(label_vector) != len(aspects):
        raise ValueError(
            f"Expected label_vector of length {len(aspects)}, got {len(label_vector)}"
        )
    parts: List[str] = []
    for aspect, label_id in zip(aspects, label_vector):
        lid = int(label_id)
        if lid in (1, 2, 3):
            parts.append(f"{aspect}#{ID_TO_LABEL[lid]}")
    if not parts:
        return "NONE"
    return " ; ".join(parts)


def _canonicalize_aspect_key(raw_key: str) -> str:
    """Normalize raw generated aspect token for resilient matching."""
    cleaned = raw_key.strip().strip("{}[]()\"' ").upper()
    cleaned = re.sub(r"\s+", "", cleaned)
    if cleaned in ("SER&ACC", "SER_ACC", "SERANDACC", "SERVICE&ACC", "SERVICE"):
        return "SER&ACC"
    return cleaned


def parse_seq2seq_output(
    text: Optional[str],
    aspects: Sequence[str] = ASPECTS,
) -> List[int]:
    """Deterministically parse ViT5 Seq2Seq output string into a 10-element int vector.

    Handles:
    - Canonical format: `"BATTERY#Positive ; CAMERA#Negative ; SCREEN#Positive"`
    - Empty / `"NONE"` / `"none"` -> all zeros
    - Braced UIT-ViSFD format: `"{BATTERY#Positive}; {CAMERA#Negative}"`
    - Colon separator noise: `"BATTERY: Positive; CAMERA: Negative"`
    - Extra spaces, trailing semicolons/periods, case differences, Vietnamese polarity aliases
    - Unknown aspects or malformed segments are safely ignored without raising.
    """
    vector = [0] * len(aspects)
    if not text:
        return vector

    cleaned = str(text).strip()
    if not cleaned:
        return vector

    upper_stripped = cleaned.strip("{}[]().,;:\"' ").upper()
    if upper_stripped in ("NONE", "NULL", "NO ASPECT", "KHÔNG CÓ", "KHONG CO"):
        return vector

    aspect_to_idx = {_canonicalize_aspect_key(a): idx for idx, a in enumerate(aspects)}

    # Split on ';' or newlines (or ',' if no ';' and looks like multiple '#' pairs)
    segments = re.split(r"[;\n]+", cleaned)
    if len(segments) == 1 and cleaned.count("#") > 1 and "," in cleaned:
        segments = cleaned.split(",")

    for seg in segments:
        seg_clean = seg.strip().strip("{}[]().,\"' ")
        if not seg_clean:
            continue

        # Accept '#' (primary) or ':' / '=' as fallback delimiter
        if "#" in seg_clean:
            raw_aspect, raw_pol = seg_clean.split("#", 1)
        elif ":" in seg_clean:
            raw_aspect, raw_pol = seg_clean.split(":", 1)
        elif "=" in seg_clean:
            raw_aspect, raw_pol = seg_clean.split("=", 1)
        else:
            continue

        canon_aspect = _canonicalize_aspect_key(raw_aspect)
        if canon_aspect not in aspect_to_idx:
            continue

        pol_clean = raw_pol.strip().strip("{}[]().,;:\"' ").lower()
        pol_clean = re.sub(r"\s+", " ", pol_clean)
        pol_id = _POLARITY_ALIASES.get(pol_clean)
        if pol_id is None:
            # Try prefix matching on first token (e.g., "Positive." or "Neg ...")
            first_tok = pol_clean.split(" ")[0] if pol_clean else ""
            pol_id = _POLARITY_ALIASES.get(first_tok)

        if pol_id in (1, 2, 3):
            idx = aspect_to_idx[canon_aspect]
            # Deterministic first-occurrence policy for duplicate mentions
            if vector[idx] == 0:
                vector[idx] = pol_id

    return vector


class ViT5Seq2SeqABSA:
    """Generative Seq2Seq ABSA wrapper around `VietAI/vit5-base`."""

    def __init__(
        self,
        backbone_name: str = "VietAI/vit5-base",
        aspects: Sequence[str] = ASPECTS,
        max_input_length: int = 192,
        max_target_length: int = 96,
        num_beams: int = 4,
        pretrained: bool = True,
        device: Union[str, torch.device] = "cpu",
        checkpoint_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.backbone_name = backbone_name
        self.aspects = list(aspects)
        self.num_aspects = len(self.aspects)
        self.max_input_length = int(max_input_length)
        self.max_target_length = int(max_target_length)
        self.num_beams = int(num_beams)
        self._device = torch.device(device)

        if checkpoint_dir is not None:
            ckpt = Path(checkpoint_dir)
            self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
            self.model = AutoModelForSeq2SeqLM.from_pretrained(str(ckpt))
        elif pretrained:
            self.tokenizer = AutoTokenizer.from_pretrained(backbone_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(backbone_name)
        else:
            cfg = AutoConfig.from_pretrained(backbone_name)
            self.tokenizer = AutoTokenizer.from_pretrained(backbone_name)
            self.model = AutoModelForSeq2SeqLM.from_config(cfg)

        self.model.to(self._device)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def to(self, device: Union[str, torch.device]) -> "ViT5Seq2SeqABSA":
        self._device = torch.device(device)
        self.model.to(self._device)
        return self

    def enable_gradient_checkpointing(self) -> None:
        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False

    def freeze_encoder_bottom_layers(self, num_unfrozen_top_layers: int) -> None:
        """Optionally freeze shared embeddings & lower encoder blocks for low-VRAM GPUs."""
        if num_unfrozen_top_layers < 0:
            return
        if hasattr(self.model, "shared"):
            for p in self.model.shared.parameters():
                p.requires_grad = False
        encoder = getattr(self.model, "encoder", None)
        blocks = getattr(encoder, "block", None) if encoder is not None else None
        if blocks is not None:
            freeze_until = max(0, len(blocks) - num_unfrozen_top_layers)
            for idx in range(freeze_until):
                for p in blocks[idx].parameters():
                    p.requires_grad = False

    def _prepare_text(self, text: str, preprocess_fn: Optional[Any] = None) -> str:
        if preprocess_fn is None:
            return format_seq2seq_input(text)
        if callable(preprocess_fn):
            out = preprocess_fn(text)
        elif hasattr(preprocess_fn, "preprocess"):
            out = preprocess_fn.preprocess(text)
        else:
            out = text
        if isinstance(out, dict):
            norm = str(out.get("text_norm") or out.get("text") or text)
        else:
            norm = str(out)
        return format_seq2seq_input(norm)

    @torch.no_grad()
    def predict_batch(
        self,
        texts: Sequence[str],
        preprocess_fn: Optional[Any] = None,
        batch_size: int = 8,
        num_beams: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run beam-search generation and parse into `[N, 10]` predictions."""
        self.model.eval()
        dev = self.device
        beams = num_beams if num_beams is not None else self.num_beams
        prompts = [self._prepare_text(t, preprocess_fn) for t in texts]

        raw_generations: List[str] = []
        parsed_preds: List[List[int]] = []

        t0 = time.perf_counter()
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc = self.tokenizer(
                batch_prompts,
                padding=True,
                truncation=True,
                max_length=self.max_input_length,
                return_tensors="pt",
            ).to(dev)
            gen_ids = self.model.generate(
                **enc,
                max_new_tokens=self.max_target_length,
                num_beams=beams,
                early_stopping=True,
            )
            decoded = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            for out_text in decoded:
                raw_generations.append(out_text)
                parsed_preds.append(parse_seq2seq_output(out_text, self.aspects))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        y_pred = (
            np.asarray(parsed_preds, dtype=np.int64)
            if parsed_preds
            else np.zeros((0, self.num_aspects), dtype=np.int64)
        )
        return {
            "y_pred": y_pred,
            "y_prob": None,
            "generated_texts": raw_generations,
            "inference_time_ms_per_sample": float(elapsed_ms / max(1, len(texts))),
        }

    @torch.no_grad()
    def explain(
        self,
        text: str,
        preprocess_fn: Optional[Any] = None,
        num_beams: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Single-review generative prediction returning generated sequence & parsed pairs."""
        t0 = time.perf_counter()
        res = self.predict_batch([text], preprocess_fn=preprocess_fn, batch_size=1, num_beams=num_beams)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_vec = res["y_pred"][0].tolist()
        gen_text = res["generated_texts"][0]

        predictions: Dict[str, Dict[str, Any]] = {}
        detected_aspects: List[Dict[str, Any]] = []
        for idx, aspect in enumerate(self.aspects):
            lid = int(pred_vec[idx])
            lname = ID_TO_LABEL[lid]
            one_hot = [1.0 if c == lid else 0.0 for c in range(4)]
            predictions[aspect] = {
                "label_id": lid,
                "label": lname,
                "confidence": 1.0,
                "mention_prob": 1.0 if lid > 0 else 0.0,
                "probs": {ID_TO_LABEL[c]: one_hot[c] for c in range(4)},
                "prob_vector": one_hot,
            }
            if lid > 0:
                detected_aspects.append(
                    {
                        "aspect": aspect,
                        "polarity": lname,
                        "label_id": lid,
                        "confidence": 1.0,
                    }
                )

        return {
            "text": text,
            "generated_text": gen_text,
            "predictions": predictions,
            "detected_aspects": detected_aspects,
            "label_vector": pred_vec,
            "latency_ms": float(latency_ms),
        }

    def predict_single(
        self,
        text: str,
        preprocess_fn: Optional[Any] = None,
        num_beams: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Single-text prediction alias matching UnifiedABSAPredictor's seq2seq contract."""
        return self.explain(text=text, preprocess_fn=preprocess_fn, num_beams=num_beams)

    def predict(
        self,
        texts: Sequence[str],
        preprocess_fn: Optional[Any] = None,
        batch_size: int = 8,
        num_beams: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """Batch prediction returning `(y_pred [N, 10], generated_texts)` tuple."""
        res = self.predict_batch(
            texts=texts,
            preprocess_fn=preprocess_fn,
            batch_size=batch_size,
            num_beams=num_beams,
        )
        return res["y_pred"], res["generated_texts"]

    def save_checkpoint(
        self,
        checkpoint_dir: Union[str, Path],
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save ViT5 weights, tokenizer, and ABSA wrapper metadata."""
        ckpt_path = Path(checkpoint_dir)
        ckpt_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(ckpt_path))
        self.tokenizer.save_pretrained(str(ckpt_path))

        meta = {
            "model_class": "ViT5Seq2SeqABSA",
            "backbone_name": self.backbone_name,
            "aspects": self.aspects,
            "max_input_length": self.max_input_length,
            "max_target_length": self.max_target_length,
            "num_beams": self.num_beams,
        }
        if extra_metadata:
            meta["metadata"] = extra_metadata
        with open(ckpt_path / "absa_vit5_config.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return ckpt_path

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_dir: Union[str, Path],
        device: Union[str, torch.device] = "cpu",
    ) -> "ViT5Seq2SeqABSA":
        """Load a saved `ViT5Seq2SeqABSA` checkpoint."""
        ckpt_path = Path(checkpoint_dir)
        meta_path = ckpt_path / "absa_vit5_config.json"
        meta: Dict[str, Any] = {}
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

        return cls(
            backbone_name=meta.get("backbone_name", "VietAI/vit5-base"),
            aspects=meta.get("aspects", ASPECTS),
            max_input_length=meta.get("max_input_length", 192),
            max_target_length=meta.get("max_target_length", 96),
            num_beams=meta.get("num_beams", 4),
            pretrained=False,
            device=device,
            checkpoint_dir=ckpt_path,
        )


def load_checkpoint(
    checkpoint_dir: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> ViT5Seq2SeqABSA:
    """Module-level convenience loader compatible with UnifiedABSAPredictor."""
    return ViT5Seq2SeqABSA.load_checkpoint(checkpoint_dir=checkpoint_dir, device=device)

