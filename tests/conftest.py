"""ARTIFICIAL test fixtures.

Every record produced here is randomly generated for unit tests only. These
fixtures are NOT the Kaggle dataset, are never used for capstone training and
their scores must never be reported as project results.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLASSES = ["Over-speeding", "Signal Jumping", "No Helmet", "Illegal Parking"]


def make_artificial_frame(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Artificial records with a weak, learnable signal and some dirty values."""
    rng = np.random.default_rng(seed)
    label = rng.choice(CLASSES, size=n, p=[0.4, 0.25, 0.2, 0.15])
    vehicle = np.where(label == "No Helmet", "Two-Wheeler",
                       rng.choice(["Car", "Truck", "Two-Wheeler", "Bus"], size=n))
    speed = np.where(label == "Over-speeding", rng.normal(95, 10, n), rng.normal(45, 15, n)).round(1)
    df = pd.DataFrame({
        "Violation ID": [f"V{i:05d}" for i in range(n)],
        "Driver Name": [f"Person {i}" for i in range(n)],
        "Violation Type": label,
        "Driver Age": rng.integers(18, 70, n).astype(str),
        "Vehicle Type": vehicle,
        "Weather Condition": rng.choice(["Clear", "Rain", "Fog"], size=n),
        "Recorded Speed": speed.astype(str),
        "Fine Amount": pd.Series(label).map({"Over-speeding": 2000, "Signal Jumping": 1000,
                                             "No Helmet": 500, "Illegal Parking": 300}).astype(str),
        "Date": pd.date_range("2023-01-01", periods=n, freq="3h").strftime("%Y-%m-%d"),
        "Mostly Empty": [""] * (n - 10) + ["x"] * 10,
        "Constant": ["same"] * n,
    })
    # Dirty values for cleaning tests
    df.loc[5, "Driver Age"] = "-4"           # impossible age -> missing
    df.loc[6, "Driver Age"] = "N/A"          # placeholder -> missing
    df.loc[7, "Weather Condition"] = "  clear  "   # spacing/case variant
    df.loc[8, "Violation Type"] = ""         # missing target -> row removed
    df.loc[9, "Recorded Speed"] = "9999"     # impossible speed -> missing
    df = pd.concat([df, df.iloc[[10, 11]]], ignore_index=True)  # 2 exact duplicates
    return df


@pytest.fixture
def artificial_csv(tmp_path: Path) -> Path:
    path = tmp_path / "artificial_fixture.csv"
    make_artificial_frame().to_csv(path, index=False)
    return path
