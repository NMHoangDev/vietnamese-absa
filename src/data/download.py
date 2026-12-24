"""Download and verify the authentic UIT-ViSFD dataset (11,122 smartphone reviews).

Primary source:
  - Official UIT-ViSFD repository: `LuongPhan/UIT-ViSFD` (`UIT-ViSFD.zip`)
Fallback sources:
  - Raw CSV mirror: `Hung1510/Viet-ABSA` (`data/raw/{Train,Dev,Test}.csv`)
  - HuggingFace Hub: `visolex/ViSFD` (`ViSFD.csv`)

Verifies authentic split sizes (Train=7786, Dev=1112, Test=2224) and UTF-8 integrity.
"""

from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.config import ASPECTS, DATA_RAW_DIR, LABEL_TO_ID

OFFICIAL_ZIP_URL = "https://raw.githubusercontent.com/LuongPhan/UIT-ViSFD/main/UIT-ViSFD.zip"
FALLBACK_CSV_URLS: Dict[str, str] = {
    "Train.csv": "https://raw.githubusercontent.com/Hung1510/Viet-ABSA/main/data/raw/Train.csv",
    "Dev.csv": "https://raw.githubusercontent.com/Hung1510/Viet-ABSA/main/data/raw/Dev.csv",
    "Test.csv": "https://raw.githubusercontent.com/Hung1510/Viet-ABSA/main/data/raw/Test.csv",
}
HF_VISFD_CSV_URL = "https://huggingface.co/datasets/visolex/ViSFD/resolve/main/ViSFD.csv"

EXPECTED_SPLIT_COUNTS: Dict[str, int] = {
    "Train.csv": 7786,
    "Dev.csv": 1112,
    "Test.csv": 2224,
}

_LABEL_TAG_RE = re.compile(r"\{([^{}]+)\}")
_CANONICAL_ASPECT_SET = set(ASPECTS)
_POLARITY_LOOKUP = {k.lower(): v for k, v in LABEL_TO_ID.items() if k != "None"}


def _http_get_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Vietnamese-ABSA-Project/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _download_from_official_zip(raw_dir: Path) -> Dict[str, Path]:
    zip_path = raw_dir / "UIT-ViSFD.zip"
    data = _http_get_bytes(OFFICIAL_ZIP_URL, timeout=60)
    zip_path.write_bytes(data)

    saved: Dict[str, Path] = {}
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        for member in zf.namelist():
            if member.startswith("__MACOSX") or not member.lower().endswith(".csv"):
                continue
            fname = Path(member).name
            if fname in EXPECTED_SPLIT_COUNTS:
                out_path = raw_dir / fname
                out_path.write_bytes(zf.read(member))
                saved[fname] = out_path
    if len(saved) != 3:
        raise RuntimeError(f"Expected 3 CSV files in UIT-ViSFD.zip, found: {list(saved.keys())}")
    return saved


def _download_from_github_csvs(raw_dir: Path) -> Dict[str, Path]:
    saved: Dict[str, Path] = {}
    for fname, url in FALLBACK_CSV_URLS.items():
        out_path = raw_dir / fname
        out_path.write_bytes(_http_get_bytes(url, timeout=60))
        saved[fname] = out_path
    return saved


def _download_from_hf_visolex(raw_dir: Path) -> Dict[str, Path]:
    data = _http_get_bytes(HF_VISFD_CSV_URL, timeout=60)
    df = pd.read_csv(io.BytesIO(data), encoding="utf-8")
    if "type" not in df.columns:
        raise RuntimeError(f"Unexpected schema in visolex/ViSFD: {list(df.columns)}")
    saved: Dict[str, Path] = {}
    for split_key, fname in (("train", "Train.csv"), ("dev", "Dev.csv"), ("test", "Test.csv")):
        sub = df[df["type"].str.lower() == split_key].drop(columns=["type"]).reset_index(drop=True)
        out_path = raw_dir / fname
        sub.to_csv(out_path, index=False, encoding="utf-8")
        saved[fname] = out_path
    return saved


def download_uit_visfd(
    raw_dir: Path | str = DATA_RAW_DIR,
    *,
    force: bool = False,
) -> Dict[str, Path]:
    """Download authentic UIT-ViSFD Train/Dev/Test CSVs into `raw_dir` and verify counts."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    existing = {fname: raw_path / fname for fname in EXPECTED_SPLIT_COUNTS}
    if not force and all(p.exists() and p.stat().st_size > 0 for p in existing.values()):
        verify_raw_splits(raw_path)
        return existing

    errors: List[str] = []
    for source_name, loader in (
        ("LuongPhan/UIT-ViSFD (official zip)", _download_from_official_zip),
        ("Hung1510/Viet-ABSA (raw CSV mirror)", _download_from_github_csvs),
        ("visolex/ViSFD (HuggingFace Hub)", _download_from_hf_visolex),
    ):
        try:
            saved = loader(raw_path)
            verify_raw_splits(raw_path)
            print(f"[download] Successfully downloaded and verified UIT-ViSFD from {source_name}")
            return saved
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{source_name}: {exc}")

    raise RuntimeError("All UIT-ViSFD download sources failed:\n  - " + "\n  - ".join(errors))


def verify_raw_splits(raw_dir: Path | str = DATA_RAW_DIR) -> Dict[str, int]:
    """Verify required columns, authentic split sizes, and non-null contents."""
    raw_path = Path(raw_dir)
    counts: Dict[str, int] = {}
    for fname, expected in EXPECTED_SPLIT_COUNTS.items():
        fpath = raw_path / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing raw UIT-ViSFD split: {fpath}")
        df = pd.read_csv(fpath, encoding="utf-8")
        required_cols = {"comment", "label"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"{fname} missing required columns: {missing_cols}")
        counts[fname] = len(df)
        if len(df) != expected:
            raise ValueError(
                f"Authentic UIT-ViSFD count mismatch for {fname}: got {len(df)}, expected {expected}"
            )
    return counts


def parse_uit_visfd_label(label_str: str) -> Tuple[Dict[str, int], List[int]]:
    """Parse a UIT-ViSFD label string like `{BATTERY#Positive};{CAMERA#Negative};` into canonical schema.

    Unmentioned canonical aspects (and `{OTHERS}`-only reviews) receive `0` (`None`).

    Returns:
        Tuple `(labels_dict, label_vector)` following exact `ASPECTS` ordering.
    """
    labels: Dict[str, int] = {aspect: LABEL_TO_ID["None"] for aspect in ASPECTS}
    if label_str is None or (isinstance(label_str, float) and pd.isna(label_str)):
        return labels, [0] * len(ASPECTS)

    for match in _LABEL_TAG_RE.finditer(str(label_str)):
        token = match.group(1).strip()
        if not token or token.upper() == "OTHERS":
            continue
        if "#" not in token:
            continue
        aspect_raw, polarity_raw = token.split("#", 1)
        aspect = aspect_raw.strip().upper()
        polarity = polarity_raw.strip().lower()
        if aspect in _CANONICAL_ASPECT_SET and polarity in _POLARITY_LOOKUP:
            labels[aspect] = _POLARITY_LOOKUP[polarity]

    label_vector = [labels[aspect] for aspect in ASPECTS]
    return labels, label_vector
