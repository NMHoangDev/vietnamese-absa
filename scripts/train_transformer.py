"""CLI entrypoint for training Tier 3 Vietnamese Transformer ABSA models.

Examples:
    # Train flagship PhoBERT Multi-Task (auto-configures for GPU/CPU)
    python scripts/train_transformer.py --model phobert_multitask --epochs 7

    # Train PhoBERT Vanilla CLS-only ablation
    python scripts/train_transformer.py --model phobert_vanilla --epochs 6

    # Train XLM-RoBERTa Multi-Task
    python scripts/train_transformer.py --model xlmr_multitask --epochs 6

    # Train ViT5 Generative Seq2Seq ABSA
    python scripts/train_transformer.py --model vit5 --epochs 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Ensure UTF-8 I/O on Windows consoles and importable project root
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
try:
    import certifi

    _ca = certifi.where()
    for _v in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE"):
        _cur = os.environ.get(_v)
        if _cur and not os.path.exists(_cur):
            os.environ[_v] = _ca
except Exception:
    pass
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.transformer.train import (
    TransformerTrainConfig,
    train_encoder_absa,
    train_vit5_absa,
)


MODEL_PRESETS = {
    "phobert_multitask": {
        "run_name": "phobert_multitask",
        "backbone_name": "vinai/phobert-base-v2",
        "mode": "multitask",
        "text_field": "text_segmented",
    },
    "phobert_vanilla": {
        "run_name": "phobert_vanilla",
        "backbone_name": "vinai/phobert-base-v2",
        "mode": "vanilla",
        "text_field": "text_segmented",
    },
    "xlmr_multitask": {
        "run_name": "xlmr_multitask",
        "backbone_name": "xlm-roberta-base",
        "mode": "multitask",
        "text_field": "text_norm",
    },
    "vit5": {
        "run_name": "vit5_seq2seq",
        "backbone_name": "VietAI/vit5-base",
        "mode": "seq2seq",
        "text_field": "text_norm",
    },
    "vit5_seq2seq": {
        "run_name": "vit5_seq2seq",
        "backbone_name": "VietAI/vit5-base",
        "mode": "seq2seq",
        "text_field": "text_norm",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Tier 3 Pre-trained Vietnamese Transformer ABSA models (PhoBERT / XLM-R / ViT5)."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="phobert_multitask",
        choices=list(MODEL_PRESETS.keys()),
        help="Model preset to train.",
    )
    parser.add_argument("--run-name", type=str, default=None, help="Override output artifact name.")
    parser.add_argument("--backbone", type=str, default=None, help="Override HuggingFace backbone name.")
    parser.add_argument(
        "--text-field",
        type=str,
        default="auto",
        choices=["auto", "text_segmented", "text_norm", "text"],
        help="JSONL text field ('text_segmented' for PhoBERT, 'text_norm' for XLM-R/ViT5).",
    )
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-head", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--focal-gamma", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--optimizer", type=str, default="auto", choices=["auto", "adamw", "adafactor"])
    parser.add_argument("--amp", type=str, default="auto", choices=["auto", "fp16", "bf16", "none"])
    parser.add_argument(
        "--gradient-checkpointing",
        type=str,
        default="auto",
        choices=["auto", "true", "false"],
    )
    parser.add_argument(
        "--freeze-embeddings",
        type=str,
        default="auto",
        choices=["auto", "true", "false"],
    )
    parser.add_argument(
        "--unfreeze-last-k",
        type=int,
        default=None,
        help="Number of top Transformer layers to unfreeze (-1=all, None=auto).",
    )
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--no-threshold-tuning", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--num-beams", type=int, default=2, help="Beam size for ViT5 generation.")
    return parser.parse_args()


def _parse_tribool(val: str):
    if val == "auto":
        return None
    return val.lower() == "true"


def main() -> None:
    args = parse_args()
    preset = MODEL_PRESETS[args.model]
    run_name = args.run_name or preset["run_name"]
    backbone = args.backbone or preset["backbone_name"]

    if preset["mode"] == "seq2seq":
        result = train_vit5_absa(
            run_name=run_name,
            backbone_name=backbone,
            epochs=args.epochs,
            batch_size=min(args.batch_size, 8),
            grad_accum_steps=max(args.grad_accum, 4),
            lr=args.lr_head,
            max_input_length=args.max_length,
            num_beams=args.num_beams,
            freeze_encoder_last_k=args.unfreeze_last_k,
            seed=args.seed,
            max_train_samples=args.max_train_samples,
            max_eval_samples=args.max_eval_samples,
        )
    else:
        text_field = preset["text_field"] if args.text_field == "auto" else args.text_field
        cfg = TransformerTrainConfig(
            run_name=run_name,
            backbone_name=backbone,
            mode=preset["mode"],
            text_field=text_field,
            epochs=args.epochs,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            grad_accum_steps=args.grad_accum,
            max_length=args.max_length,
            lr_backbone=args.lr_backbone,
            lr_head=args.lr_head,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            patience=args.patience,
            dropout=args.dropout,
            focal_gamma=args.focal_gamma,
            label_smoothing=args.label_smoothing,
            optimizer=args.optimizer,
            amp=args.amp,
            gradient_checkpointing=_parse_tribool(args.gradient_checkpointing),
            freeze_embeddings=_parse_tribool(args.freeze_embeddings),
            unfreeze_last_k=args.unfreeze_last_k,
            use_class_weights=not args.no_class_weights,
            tune_thresholds=not args.no_threshold_tuning,
            seed=args.seed,
            max_train_samples=args.max_train_samples,
            max_eval_samples=args.max_eval_samples,
        )
        result = train_encoder_absa(cfg)

    print("\n=== FINAL TRAINING SUMMARY ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
