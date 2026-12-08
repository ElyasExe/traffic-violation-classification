"""Output contract, CLI and app smoke tests (ARTIFICIAL fixtures only)."""

import json
import zipfile
import io

import numpy as np
import pandas as pd
import pytest

from src.data import load_csv
from src.pipeline import run_workflow
from src.preprocessing import RunConfig
from src.reporting import OUTPUT_FILES, json_safe, make_zip


@pytest.fixture
def run(artificial_csv, tmp_path):
    ds = load_csv(artificial_csv)
    result, paths = run_workflow(ds, RunConfig(target="violation_type", n_rows=2500), tmp_path / "outputs")
    return ds, result, paths


def test_all_output_files_written(run):
    _, result, paths = run
    assert {p.name for p in paths.values()} == set(OUTPUT_FILES.values())
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 0
        assert p.parent.name == result.run_id


def test_run_ids_consistent(run):
    _, result, paths = run
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    schema = json.loads(paths["schema"].read_text(encoding="utf-8"))
    assert summary["run_id"] == schema["run_id"] == result.run_id
    assert result.run_id in paths["results_md"].read_text(encoding="utf-8")


def test_report_schema_and_totals(run):
    _, result, paths = run
    cm = pd.read_csv(paths["cm_csv"], index_col=0)
    preds = pd.read_csv(paths["predictions"])
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert int(cm.to_numpy().sum()) == summary["row_counts"]["test_rows"] == len(preds)
    assert list(preds.columns) == ["source_row", "actual", "predicted", "correct"]
    report = pd.read_csv(paths["report"])
    assert {"class", "precision", "recall", "f1_score", "support"} <= set(report.columns)
    assert {"macro avg", "weighted avg", "accuracy"} <= set(report["class"])
    for k, v in summary["metrics"].items():
        assert 0 <= v <= 1


def test_exports_exclude_identifiers_and_leakage(run):
    _, _, paths = run
    cleaned = pd.read_csv(paths["cleaned"])
    assert not {"violation_id", "driver_name", "fine_amount"} & set(cleaned.columns)
    assert {"source_row", "split", "violation_type"} <= set(cleaned.columns)
    assert len(cleaned) == 2500


def test_second_run_gets_new_folder(run, artificial_csv, tmp_path):
    _, result, paths = run
    import time
    time.sleep(1.1)
    result2, paths2 = run_workflow(load_csv(artificial_csv), RunConfig(target="violation_type", n_rows=2600),
                                   tmp_path / "outputs")
    assert result2.run_id != result.run_id
    assert paths2["summary"].parent != paths["summary"].parent


def test_identical_runs_in_same_second_do_not_collide(artificial_csv, tmp_path, monkeypatch):
    # Reproduces the Streamlit Cloud crash (FileExistsError): same data + same settings started in
    # the same second, e.g. a double click. The clock is frozen so both runs get the same timestamp.
    from datetime import datetime as real_datetime

    import src.reporting as reporting

    class FrozenDatetime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return real_datetime(2026, 12, 8, 10, 0, 0)

    monkeypatch.setattr(reporting, "datetime", FrozenDatetime)
    ds = load_csv(artificial_csv)
    cfg = RunConfig(target="violation_type", n_rows=2500)
    r1, p1 = run_workflow(ds, cfg, tmp_path / "outputs")
    r2, p2 = run_workflow(ds, cfg, tmp_path / "outputs")
    assert r1.run_id != r2.run_id
    assert p1["summary"].exists() and p2["summary"].exists()


def test_zip_excludes_model_by_default(run):
    _, _, paths = run
    names = zipfile.ZipFile(io.BytesIO(make_zip(paths))).namelist()
    assert "12_model.joblib" not in names and len(names) == 13
    assert "12_model.joblib" in zipfile.ZipFile(io.BytesIO(make_zip(paths, include_model=True))).namelist()


def test_json_safe():
    out = json_safe({"a": np.int64(3), "b": np.float32(0.5), "c": float("nan"), "d": np.inf, "e": np.array([1, 2])})
    assert out == {"a": 3, "b": 0.5, "c": None, "d": None, "e": [1, 2]}
    json.dumps(out)


def test_cli_success_and_failures(artificial_csv, tmp_path, capsys):
    import traffic_violation_classifier as cli
    assert cli.main(["--csv", str(artificial_csv), "--target", "Violation Type", "--rows", "2500",
                     "--output-dir", str(tmp_path / "o")]) == 0
    assert cli.main(["--csv", str(artificial_csv), "--rows", "100"]) == 2
    assert cli.main(["--csv", str(tmp_path / "missing.csv")]) == 1
    assert cli.main(["--csv", str(artificial_csv), "--target", "nope"]) == 1
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_ambiguous_target_asks_for_flag(tmp_path, capsys):
    import traffic_violation_classifier as cli
    from tests.conftest import make_artificial_frame
    df = make_artificial_frame(n=2600)
    df["Offense Category"] = df["Violation Type"]
    path = tmp_path / "ambiguous.csv"
    df.to_csv(path, index=False)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--csv", str(path), "--output-dir", str(tmp_path / "o")])
    assert exc.value.code == 2
    assert "--target" in capsys.readouterr().err
