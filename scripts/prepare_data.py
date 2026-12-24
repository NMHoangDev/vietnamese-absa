"""End-to-end UIT-ViSFD data preparation, preprocessing, leakage audit, and EDA script.

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --force-download
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

# Ensure project root is on sys.path when invoked directly as `python scripts/prepare_data.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    ASPECTS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    ID_TO_LABEL,
    LABEL_TO_ID,
    NUM_ASPECTS,
    ensure_dirs,
)
from src.data.dataset import save_jsonl  # noqa: E402
from src.data.download import download_uit_visfd, parse_uit_visfd_label  # noqa: E402
from src.data.preprocess import detect_teencode_hits, preprocess_pair  # noqa: E402
from src.data.teencode import CONTRAST_CUES, NEGATION_CUES  # noqa: E402


def _compile_cue_regex(cues: List[str]) -> re.Pattern:
    word_char = r"0-9A-Za-zÀ-ỹà-ỹ_"
    sorted_cues = sorted(set(cues), key=len, reverse=True)
    return re.compile(
        rf"(?<![{word_char}])(" + "|".join(re.escape(c) for c in sorted_cues) + rf")(?![{word_char}])",
        re.IGNORECASE | re.UNICODE,
    )


_NEGATION_RE = _compile_cue_regex(NEGATION_CUES)
_CONTRAST_RE = _compile_cue_regex(CONTRAST_CUES)


def _length_percentiles(lengths: List[int]) -> Dict[str, Any]:
    arr = np.asarray(lengths, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std()), 2),
        "min": int(arr.min()),
        "p25": round(float(np.percentile(arr, 25)), 1),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p75": round(float(np.percentile(arr, 75)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
        "max": int(arr.max()),
        "pct_le_64": round(float((arr <= 64).mean() * 100.0), 2),
        "pct_le_128": round(float((arr <= 128).mean() * 100.0), 2),
        "pct_le_256": round(float((arr <= 256).mean() * 100.0), 2),
    }


def process_split(
    csv_path: Path,
    *,
    normalize_teencode: bool = True,
    map_emoji: bool = True,
    lowercase: bool = False,
) -> tuple[List[Dict[str, Any]], List[str]]:
    """Parse one raw UIT-ViSFD CSV into unified records + raw label strings."""
    df = pd.read_csv(csv_path, encoding="utf-8")
    records: List[Dict[str, Any]] = []
    raw_labels: List[str] = []

    for row_idx, row in df.iterrows():
        sample_id = int(row["index"]) if "index" in df.columns and pd.notna(row["index"]) else int(row_idx)
        raw_text = "" if pd.isna(row["comment"]) else str(row["comment"])
        raw_label = "" if pd.isna(row["label"]) else str(row["label"])
        n_stars = None
        if "n_star" in df.columns and pd.notna(row["n_star"]):
            n_stars = int(row["n_star"])

        pp = preprocess_pair(
            raw_text,
            normalize_teencode=normalize_teencode,
            map_emoji=map_emoji,
            lowercase=lowercase,
        )
        labels_dict, label_vector = parse_uit_visfd_label(raw_label)

        records.append(
            {
                "id": sample_id,
                "text": raw_text,
                "text_norm": pp["text_norm"],
                "text_segmented": pp["text_segmented"],
                "labels": labels_dict,
                "label_vector": label_vector,
                "n_stars": n_stars,
            }
        )
        raw_labels.append(raw_label)

    return records, raw_labels


def save_processed_csv(records: List[Dict[str, Any]], raw_labels: List[str], out_csv: Path) -> None:
    """Write companion processed CSV with expanded aspect columns for easy inspection."""
    rows = []
    for rec, raw_lbl in zip(records, raw_labels):
        row: Dict[str, Any] = {
            "id": rec["id"],
            "text": rec["text"],
            "text_norm": rec["text_norm"],
            "text_segmented": rec["text_segmented"],
            "n_stars": rec["n_stars"],
            "raw_label": raw_lbl,
        }
        for asp, val in zip(ASPECTS, rec["label_vector"]):
            row[asp] = val
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")


def compute_eda_stats(splits: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Compute comprehensive EDA statistics across all splits and linguistic phenomena."""
    all_records = [rec for s in ("train", "dev", "test") for rec in splits[s]]
    total_n = len(all_records)

    # 1. Leakage check (raw exact text + normalized text)
    raw_sets = {s: {r["text"].strip() for r in recs} for s, recs in splits.items()}
    norm_sets = {s: {r["text_norm"].strip().lower() for r in recs} for s, recs in splits.items()}
    leakage = {
        "exact_raw_overlap": {
            "train_dev": len(raw_sets["train"] & raw_sets["dev"]),
            "train_test": len(raw_sets["train"] & raw_sets["test"]),
            "dev_test": len(raw_sets["dev"] & raw_sets["test"]),
        },
        "normalized_lower_overlap": {
            "train_dev": len(norm_sets["train"] & norm_sets["dev"]),
            "train_test": len(norm_sets["train"] & norm_sets["test"]),
            "dev_test": len(norm_sets["dev"] & norm_sets["test"]),
        },
    }

    # 2. Split sizes and star rating distribution
    split_summary: Dict[str, Any] = {}
    for s, recs in splits.items():
        star_counts = Counter(r["n_stars"] for r in recs if r["n_stars"] is not None)
        split_summary[s] = {
            "count": len(recs),
            "pct": round(len(recs) / total_n * 100.0, 2),
            "n_star_distribution": {str(k): int(star_counts.get(k, 0)) for k in range(1, 6)},
        }

    # 3. Per-aspect frequency & polarity imbalance ratios
    aspect_stats: Dict[str, Any] = {}
    for a_idx, asp in enumerate(ASPECTS):
        total_counts = Counter(r["label_vector"][a_idx] for r in all_records)
        per_split_counts: Dict[str, Dict[str, int]] = {}
        for s, recs in splits.items():
            sc = Counter(r["label_vector"][a_idx] for r in recs)
            per_split_counts[s] = {
                ID_TO_LABEL[cid]: int(sc.get(cid, 0)) for cid in range(4)
            }
        neg_c = int(total_counts.get(LABEL_TO_ID["Negative"], 0))
        neu_c = int(total_counts.get(LABEL_TO_ID["Neutral"], 0))
        pos_c = int(total_counts.get(LABEL_TO_ID["Positive"], 0))
        none_c = int(total_counts.get(LABEL_TO_ID["None"], 0))
        active_c = neg_c + neu_c + pos_c
        pol_vals = [c for c in (neg_c, neu_c, pos_c) if c > 0]
        imbalance_ratio = round(max(pol_vals) / min(pol_vals), 2) if len(pol_vals) >= 2 else None
        none_vs_active = round(none_c / active_c, 2) if active_c > 0 else None

        aspect_stats[asp] = {
            "total": {
                "None": none_c,
                "Negative": neg_c,
                "Neutral": neu_c,
                "Positive": pos_c,
            },
            "active_count": active_c,
            "active_pct": round(active_c / total_n * 100.0, 2),
            "polarity_imbalance_ratio": imbalance_ratio,
            "none_to_active_ratio": none_vs_active,
            "per_split": per_split_counts,
        }

    # Overall polarity counts across all active aspect mentions
    overall_pol = Counter()
    for r in all_records:
        for val in r["label_vector"]:
            if val != 0:
                overall_pol[ID_TO_LABEL[val]] += 1

    # 4. Aspects per review & mixed-polarity multi-aspect reviews
    active_counts_per_review: List[int] = []
    mixed_polarity_count = 0
    zero_aspect_count = 0
    cooccur = np.zeros((NUM_ASPECTS, NUM_ASPECTS), dtype=int)

    for r in all_records:
        vec = r["label_vector"]
        active_indices = [i for i, v in enumerate(vec) if v != 0]
        active_counts_per_review.append(len(active_indices))
        if len(active_indices) == 0:
            zero_aspect_count += 1
        pols = {vec[i] for i in active_indices}
        if LABEL_TO_ID["Positive"] in pols and LABEL_TO_ID["Negative"] in pols:
            mixed_polarity_count += 1
        for i in active_indices:
            for j in active_indices:
                cooccur[i, j] += 1

    apr_arr = np.asarray(active_counts_per_review, dtype=np.float64)
    apr_hist = Counter(active_counts_per_review)

    # 5. Token & character length percentiles
    char_lens = [len(r["text"]) for r in all_records]
    norm_tok_lens = [len(r["text_norm"].split()) for r in all_records]
    seg_tok_lens = [len(r["text_segmented"].split()) for r in all_records]

    # 6. Vietnamese linguistic phenomena (negation, contrast, teencode, emojis)
    neg_reviews = 0
    contrast_reviews = 0
    teencode_reviews = 0
    emoji_reviews = 0
    emoji_token_counts = Counter()
    teencode_counter = Counter()

    for r in all_records:
        raw_t = r["text"]
        norm_t = r["text_norm"]
        if _NEGATION_RE.search(raw_t) or _NEGATION_RE.search(norm_t):
            neg_reviews += 1
        if _CONTRAST_RE.search(raw_t) or _CONTRAST_RE.search(norm_t):
            contrast_reviews += 1
        hits = detect_teencode_hits(raw_t)
        if hits:
            teencode_reviews += 1
            teencode_counter.update(hits)
        em_hits = [tok for tok in ("emoji_pos", "emoji_neg", "emoji_neu") if tok in norm_t]
        if em_hits:
            emoji_reviews += 1
            for tok in ("emoji_pos", "emoji_neg", "emoji_neu"):
                cnt = norm_t.count(tok)
                if cnt > 0:
                    emoji_token_counts[tok] += cnt

    return {
        "dataset": "UIT-ViSFD",
        "source": "LuongPhan/UIT-ViSFD (official GitHub release)",
        "total_samples": total_n,
        "aspects": ASPECTS,
        "label_to_id": LABEL_TO_ID,
        "splits": split_summary,
        "leakage_check": leakage,
        "overall_active_polarity": {
            "Negative": int(overall_pol["Negative"]),
            "Neutral": int(overall_pol["Neutral"]),
            "Positive": int(overall_pol["Positive"]),
            "total_mentions": int(sum(overall_pol.values())),
        },
        "aspect_distribution": aspect_stats,
        "aspects_per_review": {
            "mean": round(float(apr_arr.mean()), 3),
            "std": round(float(apr_arr.std()), 3),
            "median": float(np.median(apr_arr)),
            "min": int(apr_arr.min()),
            "max": int(apr_arr.max()),
            "zero_canonical_aspect_reviews": zero_aspect_count,
            "multi_aspect_reviews_ge2": int((apr_arr >= 2).sum()),
            "multi_aspect_pct": round(float((apr_arr >= 2).mean() * 100.0), 2),
            "mixed_pos_and_neg_reviews": mixed_polarity_count,
            "mixed_pos_and_neg_pct": round(mixed_polarity_count / total_n * 100.0, 2),
            "histogram": {str(k): int(v) for k, v in sorted(apr_hist.items())},
        },
        "length_stats": {
            "raw_char_length": _length_percentiles(char_lens),
            "text_norm_word_count": _length_percentiles(norm_tok_lens),
            "text_segmented_token_count": _length_percentiles(seg_tok_lens),
        },
        "linguistic_phenomena": {
            "negation_reviews": neg_reviews,
            "negation_pct": round(neg_reviews / total_n * 100.0, 2),
            "contrast_reviews": contrast_reviews,
            "contrast_pct": round(contrast_reviews / total_n * 100.0, 2),
            "teencode_reviews": teencode_reviews,
            "teencode_pct": round(teencode_reviews / total_n * 100.0, 2),
            "top_25_teencode_terms": [
                {"term": term, "count": int(cnt)}
                for term, cnt in teencode_counter.most_common(25)
            ],
            "emoji_reviews": emoji_reviews,
            "emoji_pct": round(emoji_reviews / total_n * 100.0, 2),
            "emoji_token_counts": dict(emoji_token_counts),
        },
        "aspect_cooccurrence_matrix": {
            "aspects": ASPECTS,
            "counts": cooccur.tolist(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download, preprocess, and analyze UIT-ViSFD.")
    parser.add_argument("--force-download", action="store_true", help="Re-download raw files even if present.")
    parser.add_argument("--no-teencode", action="store_true", help="Disable teencode normalization.")
    parser.add_argument("--no-emoji", action="store_true", help="Disable emoji sentiment token mapping.")
    parser.add_argument("--lowercase", action="store_true", help="Lowercase preprocessed text.")
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DATA_PROCESSED_DIR)
    args = parser.parse_args()

    ensure_dirs()
    t0 = time.perf_counter()

    print("[prepare_data] Step 1/4: Ensuring raw UIT-ViSFD CSVs...")
    raw_files = download_uit_visfd(args.raw_dir, force=args.force_download)

    print("[prepare_data] Step 2/4: Running Vietnamese NLP preprocessing (Unicode NFC, tone, emoji, teencode, pyvi segmentation)...")
    splits: Dict[str, List[Dict[str, Any]]] = {}
    for split_name, fname in (("train", "Train.csv"), ("dev", "Dev.csv"), ("test", "Test.csv")):
        s_t0 = time.perf_counter()
        records, raw_labels = process_split(
            raw_files[fname],
            normalize_teencode=not args.no_teencode,
            map_emoji=not args.no_emoji,
            lowercase=args.lowercase,
        )
        splits[split_name] = records

        out_jsonl = args.processed_dir / f"{split_name}.jsonl"
        out_csv = args.processed_dir / f"{split_name}.csv"
        save_jsonl(records, out_jsonl)
        save_processed_csv(records, raw_labels, out_csv)
        dt = time.perf_counter() - s_t0
        print(f"  - {split_name:5s}: {len(records):5d} records -> {out_jsonl.name} & {out_csv.name} ({dt:.2f}s)")

    print("[prepare_data] Step 3/4: Computing comprehensive EDA statistics & leakage verification...")
    eda_stats = compute_eda_stats(splits)
    eda_path = args.processed_dir / "eda_stats.json"
    eda_path.write_text(json.dumps(eda_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[prepare_data] Step 4/4: Summary")
    leak = eda_stats["leakage_check"]["exact_raw_overlap"]
    print(f"  - Total samples : {eda_stats['total_samples']}")
    print(f"  - Exact leakage : train&dev={leak['train_dev']}, train&test={leak['train_test']}, dev&test={leak['dev_test']}")
    print(f"  - Mixed pos/neg : {eda_stats['aspects_per_review']['mixed_pos_and_neg_reviews']} ({eda_stats['aspects_per_review']['mixed_pos_and_neg_pct']}%)")
    print(f"  - Linguistic    : teencode={eda_stats['linguistic_phenomena']['teencode_pct']}%, negation={eda_stats['linguistic_phenomena']['negation_pct']}%, contrast={eda_stats['linguistic_phenomena']['contrast_pct']}%, emoji={eda_stats['linguistic_phenomena']['emoji_pct']}%")
    print(f"  - Saved EDA     : {eda_path}")
    print(f"[prepare_data] Done in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
