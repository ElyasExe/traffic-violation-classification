"""Cleaning, splitting, preprocessing and model tests (ARTIFICIAL fixtures only)."""

import numpy as np
import pandas as pd
import pytest

from src.data import load_csv
from src.modeling import (
    IQRClipper,
    build_pipeline,
    load_trusted_model,
    predict_records,
    train_and_evaluate,
    validate_new_records,
)
from src.preprocessing import ClassSupportError, RunConfig, check_class_support, prepare_data, stratified_sample


@pytest.fixture
def prepared(artificial_csv):
    return prepare_data(load_csv(artificial_csv), RunConfig(target="violation_type", n_rows=2500))


def test_cleaning_counts(prepared):
    audit = prepared.audit.to_frame()
    dup = audit[audit["detail"].str.startswith("Exact duplicate")].iloc[0]
    assert dup["affected"] == 2
    missing_target = audit[audit["detail"].str.startswith("Rows with missing target")].iloc[0]
    assert missing_target["affected"] == 1
    noise = audit[(audit["step"] == "noise") & (audit["column"] == "driver_age")]
    assert noise["affected"].sum() >= 1
    assert prepared.counts["valid_rows_after_cleaning"] == 2999
    assert prepared.counts["rows_used"] == 2500


def test_identifiers_proxies_and_empty_columns_excluded(prepared):
    excluded = set(prepared.feature_decisions.query("decision == 'excluded'")["column"])
    assert {"violation_id", "driver_name", "fine_amount", "mostly_empty", "constant"} <= excluded
    assert "violation_type" not in prepared.features
    assert "recorded_speed" in prepared.numeric_features
    assert "vehicle_type" in prepared.categorical_features


def test_case_variants_merged(prepared):
    assert "clear" not in set(prepared.cleaned["weather_condition"].dropna())


def test_disjoint_stratified_split(prepared):
    assert len(prepared.train_idx.intersection(prepared.test_idx)) == 0
    assert len(prepared.train_idx) == 2000 and len(prepared.test_idx) == 500
    assert set(prepared.y_train) == set(prepared.y_test)
    tr = prepared.y_train.value_counts(normalize=True)
    te = prepared.y_test.value_counts(normalize=True)
    assert (tr - te).abs().max() < 0.01


def test_sampling_is_deterministic_and_stratified():
    df = pd.DataFrame({"y": ["a"] * 600 + ["b"] * 300 + ["c"] * 100, "x": range(1000)})
    s1 = stratified_sample(df, "y", 500, 42)
    s2 = stratified_sample(df, "y", 500, 42)
    assert s1.index.equals(s2.index)
    assert s1["y"].value_counts().to_dict() == {"a": 300, "b": 150, "c": 50}


def test_class_support_check():
    with pytest.raises(ClassSupportError):
        check_class_support(pd.Series(["a"] * 50 + ["b"]), 0.2)


def test_group_overlap_prevented(tmp_path):
    from tests.conftest import make_artificial_frame
    df = make_artificial_frame(n=2600)
    # Copy 200 records with new IDs: identical predictors, different identifiers
    copies = df.iloc[:200].copy()
    copies["Violation ID"] = [f"C{i}" for i in range(200)]
    copies["Driver Name"] = [f"Copy {i}" for i in range(200)]
    path = tmp_path / "groups.csv"
    pd.concat([df, copies]).to_csv(path, index=False)
    p = prepare_data(load_csv(path), RunConfig(target="violation_type", n_rows=2800))
    assert "group-aware" in p.split_method
    key = lambda idx: pd.util.hash_pandas_object(p.cleaned.loc[idx, p.features], index=False)
    assert not set(key(p.train_idx)) & set(key(p.test_idx))


def test_iqr_clipper_fits_on_training_only():
    train = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    clip = IQRClipper().fit(train)
    q1, q3 = 2.0, 4.0
    assert clip.lower_[0] == pytest.approx(q1 - 1.5 * 2) and clip.upper_[0] == pytest.approx(q3 + 1.5 * 2)
    test = np.array([[100.0], [-100.0], [3.0]])
    out = clip.transform(test)
    assert out[0, 0] == pytest.approx(7.0) and out[1, 0] == pytest.approx(-1.0) and out[2, 0] == 3.0
    assert clip.count_outside(test).tolist() == [2]
    assert clip.lower_[0] == pytest.approx(-1.0)  # unchanged by transform on test data


def test_iqr_clipper_zero_iqr_binary_and_empty_columns():
    X = np.array([[0, 5, np.nan], [1, 5, np.nan], [0, 5, np.nan], [1, 50, np.nan]], dtype=float)
    clip = IQRClipper().fit(X)
    assert not clip.clipped_columns_.any()
    assert np.array_equal(clip.transform(X), X, equal_nan=True)


def test_pipeline_imputes_and_handles_unseen_categories():
    X = pd.DataFrame({"num": [1.0, 2.0, np.nan, 4.0] * 10, "cat": ["a", "b", None, "a"] * 10})
    y = pd.Series(["x", "y", "x", "y"] * 10)
    model = build_pipeline(["num"], ["cat"]).fit(X, y)
    new = pd.DataFrame({"num": [np.nan], "cat": ["never_seen"]})
    assert model.predict(new)[0] in {"x", "y"}


@pytest.fixture
def result(prepared):
    return train_and_evaluate(prepared, "run_test")


def test_evaluation_consistency(result, prepared):
    assert int(result.confusion.to_numpy().sum()) == len(prepared.test_idx)
    assert len(result.predictions) == len(prepared.test_idx)
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        assert 0.0 <= result.metrics[key] <= 1.0
        assert 0.0 <= result.baseline_metrics[key] <= 1.0
    assert list(result.confusion.index) == list(result.confusion.columns) == result.labels
    acc = result.predictions["correct"].mean()
    assert acc == pytest.approx(result.metrics["accuracy"])


def test_model_settings(result):
    rf = result.model.named_steps["classifier"]
    assert (rf.n_estimators, rf.class_weight, rf.random_state, rf.min_samples_leaf, rf.n_jobs) == \
        (300, "balanced", 42, 2, -1)


def test_inference_validation(result):
    schema = result.feature_schema
    good = pd.DataFrame([{f["name"]: (f["train_median"] if f["type"] == "numeric" else f["categories"][0])
                          for f in schema["features"]}])
    X, errors, _ = validate_new_records(good, schema)
    assert not errors
    assert predict_records(result.model, X).shape == (1, 2)
    with_target = good.assign(violation_type="No Helmet")
    assert validate_new_records(with_target, schema)[1]
    bad = good.copy()
    bad[schema["features"][0]["name"]] = "abc"
    assert any("number" in e for e in validate_new_records(bad, schema)[1])
    assert validate_new_records(good.drop(columns=[schema["features"][0]["name"]]), schema)[1]


def test_model_reload(tmp_path, result, prepared):
    from src.modeling import save_model
    path = tmp_path / "12_model.joblib"
    save_model(result.model, path)
    reloaded = load_trusted_model(path)
    assert (reloaded.predict(prepared.X_test) == result.y_pred).all()
    other = tmp_path / "uploaded.joblib"
    other.write_bytes(b"x")
    with pytest.raises(Exception):
        load_trusted_model(other)
