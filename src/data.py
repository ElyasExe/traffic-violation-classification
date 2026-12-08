"""Loading, validating and inspecting the raw CSV.

Nothing in this module assumes a particular schema: column names are read from
the actual file and only *proposed* as target candidates.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Project-wide constants (taken from the project documentation)
# --------------------------------------------------------------------------
MIN_VALID_ROWS = 2_500          # stricter of paper (2,400) and whiteboard (2,500)
MAX_VALID_ROWS = 4_000
DEFAULT_ROWS = 4_000
RANDOM_STATE = 42
MAX_UPLOAD_MB = 50

DATASET_SOURCE = {
    "title": "Indian Traffic Violation",
    "url": "https://www.kaggle.com/datasets/khushikyad001/indian-traffic-violation",
    "contributor": "Khushi Yadav (Kaggle user khushikyad001)",
    "license": "MIT (as listed in Kaggle dataset metadata)",
    "subtitle": "Indian Traffic Violation Dataset (2023-2024)",
    "described_records": "Kaggle description states 4,000 records",
    "collection_method": "Not described on the Kaggle page",
    "synthetic_status": (
        "NOT STATED by the contributor, and the data looks randomly generated. In the Kaggle CSV "
        "(SHA-256 f1f602bb...) every attribute is spread almost evenly and shows no association with "
        "the violation type, dates run one per day from 2023-01-01 to 2033-12-13 (contradicting the "
        "'2023-2024' subtitle), and records contradict their labels (e.g. 'No Helmet' with helmet worn = "
        "Yes). Treat it as likely synthetic; results are an educational exercise on this dataset only."
    ),
    "metadata_checked": "Kaggle API metadata read on 2026-12-07",
}

# Text values that mean "no value". "unknown" and "none" are NOT listed because
# they can be genuine categories (e.g. "None" previous violations).
PLACEHOLDERS = {"", "na", "n/a", "nan", "null", "-", "--", "?", "#n/a", "nil"}

# Header patterns for direct personal / record identifiers. These are masked in
# previews and never used as predictors.
IDENTIFIER_PATTERN = re.compile(
    r"(^|_)(id|uid|uuid|name|first_name|last_name|full_name|phone|mobile|contact|"
    r"email|address|plate|plate_number|number_plate|registration_no|"
    r"registration_number|license_no|license_number|licence_no|licence_number|"
    r"dl_no|dl_number|aadhaar|aadhar|pan|vehicle_no|vehicle_number|challan_no|"
    r"challan_number|ticket_no|ticket_number|record_no|serial_no|officer_id|"
    r"badge|badge_number)($|_)"
)

TARGET_KEYWORDS = [
    ("violation_type", 100),
    ("violation_category", 95),
    ("offense_type", 90),
    ("offence_type", 90),
    ("violation", 60),
    ("offense", 50),
    ("offence", 50),
    ("category", 20),
]
# Words that make a column a poor target even if it mentions "violation".
TARGET_STOPWORDS = ("id", "count", "previous", "prior", "fine", "amount", "number",
                    "no", "date", "time", "paid", "total")


class DatasetError(ValueError):
    """Raised when the CSV cannot be used; message explains how to fix it."""


@dataclass
class LoadedDataset:
    """A CSV loaded from disk or upload, with normalized headers."""

    df: pd.DataFrame                       # normalized column names, raw values
    filename: str
    sha256: str
    size_bytes: int
    encoding: str
    raw_shape: tuple[int, int]
    column_map: dict[str, str]             # normalized -> original header
    warnings: list[str] = field(default_factory=list)

    @property
    def data_key(self) -> str:
        return self.sha256[:12]


# --------------------------------------------------------------------------
# Small helpers named in the paper
# --------------------------------------------------------------------------
def norm_col(name: Any) -> str:
    """Normalize a header to lowercase snake_case ("Violation Type" -> "violation_type")."""
    text = str(name).strip().lower()
    text = re.sub(r"[^0-9a-z]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "column"


def clean_text(value: Any) -> Any:
    """Trim text and collapse repeated whitespace. Non-text values pass through."""
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value).strip()
    return value


def is_identifier_name(column: str) -> bool:
    """True when a normalized header looks like a direct identifier."""
    return bool(IDENTIFIER_PATTERN.search(column))


def guess_target(columns: list[str]) -> list[str]:
    """Return candidate target columns, best first.

    This only *proposes* candidates. The user must confirm the target in the
    app, or pass ``--target`` on the command line when there is ambiguity.
    """
    scored: list[tuple[int, str]] = []
    for col in columns:
        c = norm_col(col)
        tokens = set(c.split("_"))
        if tokens & set(TARGET_STOPWORDS):
            continue
        best = 0
        for keyword, score in TARGET_KEYWORDS:
            if c == keyword:
                best = max(best, score + 10)
            elif keyword in c:
                best = max(best, score)
        if best:
            scored.append((best, col))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [col for _, col in scored]


def normalize_headers(headers: list[str]) -> tuple[list[str], dict[str, str], list[str]]:
    """Normalize headers and resolve collisions with numbered suffixes.

    Returns (new_headers, normalized->original map, warnings).
    """
    new: list[str] = []
    mapping: dict[str, str] = {}
    warnings: list[str] = []
    seen: dict[str, int] = {}
    for original in headers:
        base = norm_col(original)
        name = base
        if base in seen:
            seen[base] += 1
            name = f"{base}_{seen[base]}"
            while name in mapping:
                seen[base] += 1
                name = f"{base}_{seen[base]}"
            warnings.append(
                f"Header '{original}' normalizes to '{base}', which already exists; "
                f"renamed to '{name}'."
            )
        else:
            seen[base] = 1
        new.append(name)
        mapping[name] = str(original)
    return new, mapping, warnings


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _read_bytes(source: str | Path | bytes | BinaryIO) -> tuple[bytes, str]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DatasetError(f"CSV file not found: {path}. Check the --csv path.")
        if path.suffix.lower() != ".csv":
            raise DatasetError(f"'{path.name}' is not a .csv file.")
        return path.read_bytes(), path.name
    if isinstance(source, bytes):
        return source, "uploaded.csv"
    data = source.read()
    name = getattr(source, "name", "uploaded.csv")
    return data, Path(str(name)).name


def load_csv(source: str | Path | bytes | BinaryIO, filename: str | None = None) -> LoadedDataset:
    """Read a CSV safely and normalize its headers.

    Handles empty files, undecodable text, malformed rows and duplicate or
    colliding headers with messages that say what to do next.
    """
    raw_bytes, detected_name = _read_bytes(source)
    filename = filename or detected_name
    size = len(raw_bytes)
    if size == 0:
        raise DatasetError("The CSV file is empty. Download the original file from Kaggle again.")
    if size > MAX_UPLOAD_MB * 1024 * 1024:
        raise DatasetError(f"The file is larger than {MAX_UPLOAD_MB} MB; this is not the expected dataset.")

    text = None
    encoding = ""
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            encoding = enc
            break
        except UnicodeDecodeError:
            continue
    if text is None or "\x00" in text[:4096]:
        raise DatasetError("The file is not readable text. Make sure you selected the CSV, not a ZIP or Excel file.")

    # Read the header with the csv module so duplicate headers can be detected
    # before pandas silently renames them ("A", "A.1").
    try:
        header = next(csv.reader(io.StringIO(text)))
    except StopIteration:
        raise DatasetError("The CSV has no header row.") from None
    except csv.Error as exc:
        raise DatasetError(f"The CSV header could not be parsed: {exc}") from None
    header = [h.strip() for h in header]
    if not any(header):
        raise DatasetError("The CSV header row is blank.")

    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False,
                         header=None, skiprows=1, names=range(len(header)))
    except pd.errors.EmptyDataError:
        raise DatasetError("The CSV has a header but no data rows.") from None
    except pd.errors.ParserError as exc:
        raise DatasetError(
            f"The CSV is malformed ({exc}). Some rows have more fields than the header; "
            "re-download the original file instead of editing it in Excel."
        ) from None
    if df.empty:
        raise DatasetError("The CSV has a header but no data rows.")

    warnings: list[str] = []
    dup_headers = sorted({h for h in header if header.count(h) > 1})
    if dup_headers:
        warnings.append(f"Duplicate header names in the file: {dup_headers}. They were numbered.")
    new_cols, mapping, collision_warnings = normalize_headers(header)
    warnings.extend(collision_warnings)
    df.columns = new_cols
    # Blank cells become NaN; other text is kept exactly as written for now.
    df = df.mask(df == "")  # (replace() does not touch pandas 3 string columns)

    return LoadedDataset(
        df=df,
        filename=filename,
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        size_bytes=size,
        encoding=encoding,
        raw_shape=(int(df.shape[0]), int(df.shape[1])),
        column_map=mapping,
        warnings=warnings,
    )


# --------------------------------------------------------------------------
# Inspection (head / shape / info / describe / isna)
# --------------------------------------------------------------------------
def mask_identifiers(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with identifier-like columns masked for display/export."""
    out = df.copy()
    for col in out.columns:
        if is_identifier_name(str(col)):
            out[col] = out[col].where(out[col].isna(), "*** masked ***")
    return out


def _infer_display_type(series: pd.Series) -> str:
    non_null = series.dropna()
    if non_null.empty:
        return "empty"
    numeric = pd.to_numeric(non_null, errors="coerce")
    if numeric.notna().mean() >= 0.95:
        return "numeric-looking text"
    return "text"


def inspect_dataset(ds: LoadedDataset) -> dict[str, Any]:
    """Summary used by the Dataset page and 01_dataset_inspection.json."""
    df = ds.df
    columns = []
    for col in df.columns:
        s = df[col]
        columns.append({
            "original_name": ds.column_map.get(col, col),
            "normalized_name": col,
            "stored_dtype": str(s.dtype),
            "looks_like": _infer_display_type(s),
            "non_null": int(s.notna().sum()),
            "missing": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean() * 100), 2),
            "placeholder_text": int(s.dropna().astype(str).str.strip().str.casefold().isin(PLACEHOLDERS).sum()),
            "unique": int(s.nunique(dropna=True)),
            "identifier_like_name": is_identifier_name(col),
        })
    return {
        "file": {
            "filename": ds.filename,
            "sha256": ds.sha256,
            "size_bytes": ds.size_bytes,
            "encoding": ds.encoding,
        },
        "source_metadata": DATASET_SOURCE,
        "raw_rows": ds.raw_shape[0],
        "raw_columns": ds.raw_shape[1],
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "columns": columns,
        "target_candidates": guess_target(list(df.columns)),
        "load_warnings": ds.warnings,
    }


def describe_all(df: pd.DataFrame) -> pd.DataFrame:
    """df.describe(include='all') on a typed copy (numeric-looking text converted)."""
    typed = df.copy()
    for col in typed.columns:
        if is_identifier_name(col):
            continue
        converted = pd.to_numeric(typed[col], errors="coerce")
        if typed[col].notna().sum() and converted.notna().sum() >= 0.95 * typed[col].notna().sum():
            typed[col] = converted
    masked = mask_identifiers(typed)
    return masked.describe(include="all").T.astype(str)


def info_table(df: pd.DataFrame) -> pd.DataFrame:
    """A table equivalent of df.info()."""
    return pd.DataFrame({
        "column": df.columns,
        "non_null": [int(df[c].notna().sum()) for c in df.columns],
        "dtype": [str(df[c].dtype) for c in df.columns],
    })
