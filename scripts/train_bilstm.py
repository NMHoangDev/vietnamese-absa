"""CLI training entrypoint for Tier-2 BiLSTM Vietnamese ABSA models.

Usage examples:
    python scripts/train_bilstm.py
    python scripts/train_bilstm.py --variant attention --epochs 25 --batch-size 64
    python scripts/train_bilstm.py --variant both --embedding-init auto
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Enforce UTF-8 output on Windows consoles
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.models.bilstm.train import (
    BiLSTMTrainConfig,
    train_all_bilstm_variants,
    train_bilstm_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Tier-2 BiLSTM + Aspect-Aware Self-Attention models on UIT-ViSFD."
    )
    parser.add_argument(
        "--variant",
        choices=["both", "attention", "maxpool"],
        default="both",
        help="Which model variant(s) to train (default: both for architecture ablation).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Directory containing {train,dev,test}.jsonl",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "models",
    )
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "predictions",
    )
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "metrics",
    )
    parser.add_argument("--embed-dim", type=int, default=200)
    parser.add_argument(
        "--embedding-init",
        choices=["auto", "fasttext", "word2vec", "svd_ppmi", "xavier", "pretrained"],
        default="auto",
    )
    parser.add_argument("--pretrained-emb", type=Path, default=None)
    parser.add_argument("--no-char-cnn", action="store_true")
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--attn-dim", type=int, default=128)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None, help="cuda | cpu | auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device is None or args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Smart hardware defaults: length-bucketed batch_size=64 keeps VRAM low (~200MB) & cuts epoch time ~4x
    if device.type == "cuda":
        default_hidden = 192
        default_batch = 64
        default_epochs = 20
    else:
        default_hidden = 128
        default_batch = 64
        default_epochs = 16

    cfg = BiLSTMTrainConfig(
        embed_dim=args.embed_dim,
        embedding_init=args.embedding_init,
        pretrained_emb_path=str(args.pretrained_emb) if args.pretrained_emb else None,
        use_char_cnn=not args.no_char_cnn,
        hidden_dim=args.hidden_dim or default_hidden,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        attn_dim=args.attn_dim,
        max_len=args.max_len,
        batch_size=args.batch_size or default_batch,
        epochs=args.epochs or default_epochs,
        patience=args.patience,
        lr=args.lr,
        seed=args.seed,
    )

    print(
        f"=== Tier-2 BiLSTM ABSA Training ===\n"
        f"Device: {device} | Variant: {args.variant} | Hidden: {cfg.hidden_dim} | "
        f"Batch: {cfg.batch_size} | MaxEpochs: {cfg.epochs} | Char-CNN: {cfg.use_char_cnn}",
        flush=True,
    )

    if args.variant == "both":
        results = train_all_bilstm_variants(
            base_cfg=cfg,
            data_dir=args.data_dir,
            models_dir=args.models_dir,
            predictions_dir=args.predictions_dir,
            metrics_dir=args.metrics_dir,
            device=device,
            verbose=True,
        )
        print("\n=== Architecture Ablation Summary ===", flush=True)
        print(json.dumps(results["ablation"], ensure_ascii=False, indent=2), flush=True)
    else:
        cfg.model_type = "bilstm_attention" if args.variant == "attention" else "bilstm_maxpool"
        train_bilstm_model(
            cfg=cfg,
            data_dir=args.data_dir,
            models_dir=args.models_dir,
            predictions_dir=args.predictions_dir,
            metrics_dir=args.metrics_dir,
            device=device,
            verbose=True,
        )


if __name__ == "__main__":
    main()
