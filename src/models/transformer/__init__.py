"""Tier 3 Pre-trained Vietnamese Transformer models for ABSA (UIT-ViSFD).

Provides:
- PhoBERTMultiTaskABSA: Last-4-layer weighted pooling + Aspect-Specific Attention
  Pooling + Multi-Task Heads (Aspect Detection, Polarity, Multi-Sample Dropout Joint 4-Class).
  Also supports `mode="vanilla"` (CLS-only single head) for ablation studies and
  `xlm-roberta-base` backbones.
- ViT5Seq2SeqABSA: Generative Seq2Seq ABSA wrapper for `VietAI/vit5-base` with
  deterministic label serialization and parsing.
"""

from src.models.transformer.model import (
    ASPECTS,
    ID_TO_LABEL,
    LABEL_TO_ID,
    AspectAttentionPooling,
    PhoBERTMultiTaskABSA,
    merge_subword_attention,
)
from src.models.transformer.seq2seq_vit5 import (
    ViT5Seq2SeqABSA,
    format_seq2seq_input,
    parse_seq2seq_output,
    serialize_labels,
)

__all__ = [
    "ASPECTS",
    "LABEL_TO_ID",
    "ID_TO_LABEL",
    "AspectAttentionPooling",
    "PhoBERTMultiTaskABSA",
    "merge_subword_attention",
    "ViT5Seq2SeqABSA",
    "format_seq2seq_input",
    "serialize_labels",
    "parse_seq2seq_output",
]
