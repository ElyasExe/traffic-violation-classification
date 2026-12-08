"""Loading and validation tests (ARTIFICIAL fixtures only)."""

import pandas as pd
import pytest

from src.data import DatasetError, clean_text, guess_target, load_csv, mask_identifiers, norm_col, normalize_headers
from src.preprocessing import InsufficientDataError, RunConfig, prepare_data


def test_norm_col():
    assert norm_col("Violation Type") == "violation_type"
    assert norm_col("  Fine Amount (INR) ") == "fine_amount_inr"
    assert norm_col("###") == "column"


def test_header_collision_is_renamed_and_mapped():
    new, mapping, warnings = normalize_headers(["Violation Type", "violation_type", "Age"])
    assert new == ["violation_type", "violation_type_2", "age"]
    assert mapping["violation_type_2"] == "violation_type"
    assert warnings


def test_duplicate_headers_in_file(tmp_path):
    path = tmp_path / "dup.csv"
    path.write_text("A,A,B\n1,2,3\n", encoding="utf-8")
    ds = load_csv(path)
    assert list(ds.df.columns) == ["a", "a_2", "b"]
    assert any("Duplicate header" in w for w in ds.warnings)


def test_clean_text():
    assert clean_text("  Two   Wheeler ") == "Two Wheeler"
    assert clean_text(5) == 5


def test_guess_target_proposes_candidates_only():
    cols = ["violation_id", "violation_type", "previous_violations", "fine_amount", "vehicle_type"]
    assert guess_target(cols) == ["violation_type"]
    assert guess_target(["age", "weather"]) == []


@pytest.mark.parametrize("content,msg", [
    (b"", "empty"),
    (b"a,b\n", "no data rows"),
    (b"\x00\x01\x02\x03", "not readable"),
])
def test_invalid_csv(tmp_path, content, msg):
    path = tmp_path / "bad.csv"
    path.write_bytes(content)
    with pytest.raises(DatasetError, match=msg):
        load_csv(path)


def test_malformed_rows(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n3,4,5,6\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="malformed"):
        load_csv(path)


def test_missing_file_and_wrong_extension(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        load_csv(tmp_path / "nope.csv")
    p = tmp_path / "data.xlsx"
    p.write_bytes(b"x")
    with pytest.raises(DatasetError, match="not a .csv"):
        load_csv(p)


def test_missing_target(artificial_csv):
    ds = load_csv(artificial_csv)
    with pytest.raises(DatasetError, match="not in the dataset"):
        prepare_data(ds, RunConfig(target="no_such_column", n_rows=2500))


@pytest.mark.parametrize("rows", [2499, 4001, 0])
def test_invalid_sample_size(artificial_csv, rows):
    ds = load_csv(artificial_csv)
    with pytest.raises(DatasetError, match="between"):
        prepare_data(ds, RunConfig(target="violation_type", n_rows=rows))


def test_insufficient_valid_data(tmp_path):
    from tests.conftest import make_artificial_frame
    path = tmp_path / "small.csv"
    make_artificial_frame(n=2400).to_csv(path, index=False)
    with pytest.raises(InsufficientDataError, match="never padded"):
        prepare_data(load_csv(path), RunConfig(target="violation_type", n_rows=2500))


def test_identifiers_are_masked():
    df = pd.DataFrame({"driver_name": ["A"], "violation_id": ["V1"], "vehicle_type": ["Car"]})
    out = mask_identifiers(df)
    assert out.loc[0, "driver_name"] == "*** masked ***"
    assert out.loc[0, "violation_id"] == "*** masked ***"
    assert out.loc[0, "vehicle_type"] == "Car"


def test_blank_cells_and_placeholders_reported(tmp_path):
    from src.data import inspect_dataset
    path = tmp_path / "blanks.csv"
    path.write_text("a,b\n1,\n2,N/A\n3,x\n", encoding="utf-8")
    ds = load_csv(path)
    cols = {c["normalized_name"]: c for c in inspect_dataset(ds)["columns"]}
    assert cols["b"]["missing"] == 1
    assert cols["b"]["placeholder_text"] == 1
