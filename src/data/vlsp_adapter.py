"""VLSP-2018 ABSA dataset adapter (Restaurant & Hotel domains).

Provides clean parsing, schema conversion, and serialization for the standard
VLSP-2018 Aspect-Based Sentiment Analysis format:

    #1
    Đồ ăn rất ngon, nhân viên phục vụ nhiệt tình nhưng giá hơi đắt.
    {FOOD#QUALITY, positive}, {SERVICE#GENERAL, positive}, {RESTAURANT#PRICES, negative}

Allows the Vietnamese ABSA pipeline and models to be easily transferred to
VLSP-2018 Restaurant or Hotel datasets in addition to UIT-ViSFD.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.config import ID_TO_LABEL, LABEL_TO_ID
from src.data.preprocess import preprocess_pair

# Canonical VLSP-2018 Restaurant 12 aspects (Entity#Attribute)
VLSP2018_RESTAURANT_ASPECTS: List[str] = [
    "AMBIENCE#GENERAL",
    "DRINKS#PRICES",
    "DRINKS#QUALITY",
    "DRINKS#STYLE&OPTIONS",
    "FOOD#PRICES",
    "FOOD#QUALITY",
    "FOOD#STYLE&OPTIONS",
    "LOCATION#GENERAL",
    "RESTAURANT#GENERAL",
    "RESTAURANT#MISCELLANEOUS",
    "RESTAURANT#PRICES",
    "SERVICE#GENERAL",
]

# Polarity normalization map for VLSP-2018 (case-insensitive)
_VLSP_POLARITY_MAP: Dict[str, int] = {
    "none": LABEL_TO_ID["None"],
    "negative": LABEL_TO_ID["Negative"],
    "neg": LABEL_TO_ID["Negative"],
    "neutral": LABEL_TO_ID["Neutral"],
    "neu": LABEL_TO_ID["Neutral"],
    "positive": LABEL_TO_ID["Positive"],
    "pos": LABEL_TO_ID["Positive"],
}

# Matches `{ENTITY#ATTRIBUTE, polarity}` or `{ENTITY#ATTRIBUTE#polarity}`
_VLSP_TAG_RE = re.compile(r"\{([^{}]+)\}")


def parse_vlsp_label_line(label_line: str) -> Dict[str, int]:
    """Parse a VLSP-2018 label line into `{aspect_category: label_id}`."""
    parsed: Dict[str, int] = {}
    if not label_line or not label_line.strip():
        return parsed

    for match in _VLSP_TAG_RE.finditer(label_line):
        body = match.group(1).strip()
        if not body:
            continue
        if "," in body:
            aspect_part, pol_part = body.rsplit(",", 1)
        elif body.count("#") >= 2:
            # Handle `{ENTITY#ATTRIBUTE#polarity}` variant
            aspect_part, pol_part = body.rsplit("#", 1)
        else:
            continue

        aspect = aspect_part.strip().upper()
        pol_key = pol_part.strip().lower()
        if aspect and pol_key in _VLSP_POLARITY_MAP:
            parsed[aspect] = _VLSP_POLARITY_MAP[pol_key]
    return parsed


def parse_vlsp_text(raw_text: str) -> List[Tuple[int, str, Dict[str, int]]]:
    """Parse raw VLSP-2018 `.txt` content into `(sample_id, text, aspect_labels)` tuples."""
    records: List[Tuple[int, str, Dict[str, int]]] = []
    # Split blocks by lines starting with #<digits>
    lines = [line.rstrip("\r\n") for line in raw_text.splitlines()]
    i = 0
    n = len(lines)
    auto_id = 1

    while i < n:
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        if re.match(r"^#\d+$", line):
            sample_id = int(line[1:])
            i += 1
            text_lines: List[str] = []
            label_line = ""
            while i < n and lines[i].strip() != "" and not re.match(r"^#\d+$", lines[i].strip()):
                cur = lines[i].strip()
                if cur.startswith("{") and "}" in cur:
                    label_line = cur
                    i += 1
                    break
                text_lines.append(cur)
                i += 1
            review_text = " ".join(text_lines).strip()
            labels = parse_vlsp_label_line(label_line)
            if review_text:
                records.append((sample_id, review_text, labels))
                auto_id = max(auto_id, sample_id + 1)
        else:
            # Fallback for headerless two-line blocks (review line + label line)
            review_text = line
            labels = {}
            if i + 1 < n and lines[i + 1].strip().startswith("{"):
                labels = parse_vlsp_label_line(lines[i + 1].strip())
                i += 2
            else:
                i += 1
            records.append((auto_id, review_text, labels))
            auto_id += 1

    return records


def load_vlsp_file(
    file_path: Path | str,
    aspects: Optional[Sequence[str]] = None,
    *,
    run_preprocess: bool = True,
) -> Tuple[List[Dict], List[str]]:
    """Load a VLSP-2018 `.txt` file into the unified project JSONL record format.

    Args:
        file_path: Path to VLSP-2018 `.txt` file.
        aspects: Explicit ordered list of aspect categories. If None, uses
            `VLSP2018_RESTAURANT_ASPECTS` if all discovered aspects belong to it,
            otherwise uses sorted discovered aspects.
        run_preprocess: Whether to compute `text_norm` and `text_segmented`.

    Returns:
        Tuple of `(records, aspect_list)` where each record matches the project's
        JSONL schema (`id`, `text`, `text_norm`, `text_segmented`, `labels`,
        `label_vector`, `n_stars`).
    """
    path = Path(file_path)
    raw_text = path.read_text(encoding="utf-8")
    raw_records = parse_vlsp_text(raw_text)

    if aspects is None:
        discovered = sorted({a for _, _, lbls in raw_records for a in lbls})
        if discovered and set(discovered).issubset(set(VLSP2018_RESTAURANT_ASPECTS)):
            aspect_list = list(VLSP2018_RESTAURANT_ASPECTS)
        else:
            aspect_list = discovered if discovered else list(VLSP2018_RESTAURANT_ASPECTS)
    else:
        aspect_list = list(aspects)

    records: List[Dict] = []
    for sample_id, text, parsed_labels in raw_records:
        if run_preprocess:
            pp = preprocess_pair(text)
            text_norm = pp["text_norm"]
            text_segmented = pp["text_segmented"]
        else:
            text_norm = text
            text_segmented = text

        labels_dict = {asp: int(parsed_labels.get(asp, LABEL_TO_ID["None"])) for asp in aspect_list}
        label_vector = [labels_dict[asp] for asp in aspect_list]
        records.append(
            {
                "id": int(sample_id),
                "text": text,
                "text_norm": text_norm,
                "text_segmented": text_segmented,
                "labels": labels_dict,
                "label_vector": label_vector,
                "n_stars": None,
            }
        )

    return records, aspect_list


def format_vlsp_records(records: Iterable[Dict]) -> str:
    """Serialize unified ABSA records back into standard VLSP-2018 `.txt` format."""
    blocks: List[str] = []
    for rec in records:
        sample_id = rec["id"]
        text = rec["text"]
        tags = []
        for asp, label_id in rec["labels"].items():
            if int(label_id) != LABEL_TO_ID["None"]:
                pol_str = ID_TO_LABEL[int(label_id)].lower()
                tags.append(f"{{{asp}, {pol_str}}}")
        label_str = ", ".join(tags)
        blocks.append(f"#{sample_id}\n{text}\n{label_str}\n")
    return "\n".join(blocks)


def convert_vlsp_to_jsonl(
    input_path: Path | str,
    output_path: Path | str,
    aspects: Optional[Sequence[str]] = None,
) -> Tuple[int, List[str]]:
    """Convert a VLSP-2018 `.txt` file directly to our unified JSONL format."""
    records, aspect_list = load_vlsp_file(input_path, aspects=aspects, run_preprocess=True)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(records), aspect_list
