"""Model pipeline, training, evaluation and inference.

All learned steps (imputation, IQR bounds, scaling, one-hot categories and the
Random Forest itself) live in ONE sklearn Pipeline that is fitted on the
training split only.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import DatasetError, is_identifier_name, norm_col
from .preprocessing import PreparedData

RF_PARAMS = {
    "n_estimators": 300,
    "class_weight": "balanced",
    "random_state": 42,
    "min_samples_leaf": 2,
    "n_jobs": -1,
}


# --------------------------------------------------------------------------
# Custom transformers (kept in an importable module so joblib can reload them)
# --------------------------------------------------------------------------
class IQRClipper(BaseEstimator, TransformerMixin):
    """Cap numeric values to [Q1 - k*IQR, Q3 + k*IQR] learned during fit.

    * Bounds come only from the data passed to ``fit`` (the training split).
    * Columns with zero IQR, two or fewer distinct values (binary indicators)
      or no values at all are left unchanged.
    """

    def __init__(self, k: float = 1.5):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n_cols = X.shape[1]
        self.lower_ = np.full(n_cols, -np.inf)
        self.upper_ = np.full(n_cols, np.inf)
        self.clipped_columns_ = np.zeros(n_cols, dtype=bool)
        for j in range(n_cols):
            col = X[:, j]
            col = col[~np.isnan(col)]
            if col.size == 0 or np.unique(col).size <= 2:
                continue
            q1, q3 = np.percentile(col, [25, 75])
            iqr = q3 - q1
            if iqr <= 0:
                continue
            self.lower_[j] = q1 - self.k * iqr
            self.upper_[j] = q3 + self.k * iqr
            self.clipped_columns_[j] = True
        self.n_features_in_ = n_cols
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)

    def count_outside(self, X) -> np.ndarray:
        """How many values per column would be capped (for the audit report)."""
        X = np.asarray(X, dtype=float)
        with np.errstate(invalid="ignore"):
            return ((X < self.lower_) | (X > self.upper_)).sum(axis=0)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class CategoryToText(BaseEstimator, TransformerMixin):
    """Turn categorical input into plain Python strings with np.nan for missing.

    Makes the categorical branch robust to pandas string dtypes, numbers typed
    into the form and None values.
    """

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).astype(object)
        frame = frame.where(frame.notna(), np.nan)
        out = frame.map(lambda v: v if (isinstance(v, float) and np.isnan(v)) else str(v).strip())
        out = out.replace({"": np.nan})
        return out.to_numpy(dtype=object)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_pipeline(numeric: list[str], categorical: list[str]) -> Pipeline:
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("outlier_cap", IQRClipper()),
            ("scaler", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("to_text", CategoryToText()),
            ("imputer", SimpleImputer(strategy="most_frequent", missing_values=np.nan)),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    prep = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
    return Pipeline([
        ("preprocessing", prep),
        ("classifier", RandomForestClassifier(**RF_PARAMS)),
    ])


# --------------------------------------------------------------------------
# Results container
# --------------------------------------------------------------------------
@dataclass
class RunResult:
    run_id: str
    prepared: PreparedData
    model: Pipeline
    labels: list[str]
    y_pred: np.ndarray
    metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    per_class: pd.DataFrame
    confusion: pd.DataFrame
    predictions: pd.DataFrame
    outlier_counts: pd.DataFrame
    feature_schema: dict[str, Any]
    warnings: list[str]
    started_at: str
    finished_at: str
    environment: dict[str, str] = field(default_factory=dict)

    @property
    def misclassifications(self) -> pd.DataFrame:
        """Most common actual -> predicted confusions (off-diagonal counts)."""
        rows = []
        for actual in self.confusion.index:
            for pred in self.confusion.columns:
                if actual != pred and self.confusion.loc[actual, pred] > 0:
                    rows.append({"actual": actual, "predicted": pred, "count": int(self.confusion.loc[actual, pred])})
        frame = pd.DataFrame(rows, columns=["actual", "predicted", "count"])
        return frame.sort_values(["count", "actual"], ascending=[False, True]).reset_index(drop=True)


def _metric_block(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def environment_info() -> dict[str, str]:
    import matplotlib
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "joblib": joblib.__version__,
        "platform": platform.platform(),
    }


def build_feature_schema(prepared: PreparedData, labels: list[str]) -> dict[str, Any]:
    """Describe exactly which inputs the trained model accepts."""
    X_train = prepared.X_train
    features = []
    for col in prepared.numeric_features:
        s = X_train[col].dropna()
        features.append({
            "name": col, "type": "numeric",
            "train_min": float(s.min()) if len(s) else None,
            "train_max": float(s.max()) if len(s) else None,
            "train_median": float(s.median()) if len(s) else None,
            "integer_valued": bool(len(s) and np.allclose(s % 1, 0)),
            "missing_allowed": True,
        })
    for col in prepared.categorical_features:
        cats = sorted(X_train[col].dropna().astype(str).unique().tolist())
        mode = X_train[col].dropna().astype(str).mode()
        features.append({
            "name": col, "type": "categorical",
            "categories": cats,
            "most_frequent": str(mode.iloc[0]) if len(mode) else None,
            "unknown_category_policy": "ignored by the one-hot encoder (all zeros)",
            "missing_allowed": True,
        })
    return {
        "target": prepared.config.target,
        "classes": labels,
        "features": features,
        "rules": [
            "Only the listed features are used; any other column is ignored.",
            "The target column and identifier columns must not be supplied.",
            "Numeric fields must be numbers; blanks are filled with the training median.",
            "Categorical blanks are filled with the training most-frequent value.",
        ],
    }


def train_and_evaluate(prepared: PreparedData, run_id: str) -> RunResult:
    """Fit on the training split, evaluate once on the held-out test split."""
    started = datetime.now().isoformat(timespec="seconds")
    X_train, X_test = prepared.X_train, prepared.X_test
    y_train, y_test = prepared.y_train, prepared.y_test
    assert len(set(X_train.index) & set(X_test.index)) == 0, "train/test overlap"

    model = build_pipeline(prepared.numeric_features, prepared.categorical_features)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    base_pred = baseline.predict(X_test)

    labels = sorted(pd.unique(pd.concat([y_train, y_test])).tolist(), key=str)
    metrics = _metric_block(y_test, y_pred)
    baseline_metrics = _metric_block(y_test, base_pred)
    baseline_metrics["predicted_class"] = str(base_pred[0])

    p, r, f, sup = precision_recall_fscore_support(y_test, y_pred, labels=labels, zero_division=0)
    per_class = pd.DataFrame({"class": labels, "precision": p, "recall": r, "f1_score": f, "support": sup})
    total = int(sup.sum())
    per_class = pd.concat([per_class, pd.DataFrame([
        {"class": "accuracy", "precision": np.nan, "recall": np.nan, "f1_score": metrics["accuracy"], "support": total},
        {"class": "macro avg", "precision": metrics["macro_precision"], "recall": metrics["macro_recall"],
         "f1_score": metrics["macro_f1"], "support": total},
        {"class": "weighted avg",
         "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
         "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
         "f1_score": metrics["weighted_f1"], "support": total},
    ])], ignore_index=True)

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    confusion = pd.DataFrame(cm, index=pd.Index(labels, name="actual"), columns=pd.Index(labels, name="predicted"))
    assert int(cm.sum()) == len(y_test), "confusion matrix total differs from test size"

    predictions = pd.DataFrame({
        "source_row": prepared.cleaned.loc[prepared.test_idx, "source_row"].to_numpy(),
        "actual": y_test.to_numpy(),
        "predicted": y_pred,
    })
    predictions["correct"] = predictions["actual"] == predictions["predicted"]

    # Outlier capping counts, reported separately per split
    outlier_rows = []
    if prepared.numeric_features:
        num_pipe = model.named_steps["preprocessing"].named_transformers_["num"]
        imputer, clipper = num_pipe.named_steps["imputer"], num_pipe.named_steps["outlier_cap"]
        tr_counts = clipper.count_outside(imputer.transform(X_train[prepared.numeric_features]))
        te_counts = clipper.count_outside(imputer.transform(X_test[prepared.numeric_features]))
        for j, col in enumerate(prepared.numeric_features):
            outlier_rows.append({
                "column": col,
                "lower_bound": float(clipper.lower_[j]), "upper_bound": float(clipper.upper_[j]),
                "capping_applied": bool(clipper.clipped_columns_[j]),
                "capped_train": int(tr_counts[j]), "capped_test": int(te_counts[j]),
            })
    outlier_counts = pd.DataFrame(outlier_rows, columns=["column", "lower_bound", "upper_bound",
                                                         "capping_applied", "capped_train", "capped_test"])

    warnings = list(prepared.warnings)
    k = len(labels)
    gain = metrics["accuracy"] - baseline_metrics["accuracy"]
    if gain < 0.05:
        warnings.append(
            f"Weak performance: accuracy ({metrics['accuracy']:.1%}) is {abs(gain) * 100:.1f} percentage points "
            f"{'above' if gain >= 0 else 'below'} the majority-class baseline ({baseline_metrics['accuracy']:.1%}). "
            "The available attributes carry little or no information about the violation category in this dataset."
        )
    if metrics["macro_f1"] < 1.5 / k:
        warnings.append(f"Macro F1 ({metrics['macro_f1']:.3f}) is close to chance level for {k} classes (~{1 / k:.3f}).")
    if metrics["accuracy"] >= 0.98:
        warnings.append("Suspiciously high accuracy (>= 98%). Review the included features for target leakage "
                        "before reporting these results.")
    zero_recall = per_class.loc[per_class["class"].isin(labels) & (per_class["recall"] == 0), "class"].tolist()
    if zero_recall:
        warnings.append(f"Classes never correctly predicted in the test set: {zero_recall}.")

    return RunResult(
        run_id=run_id, prepared=prepared, model=model, labels=labels, y_pred=y_pred,
        metrics=metrics, baseline_metrics=baseline_metrics, per_class=per_class,
        confusion=confusion, predictions=predictions, outlier_counts=outlier_counts,
        feature_schema=build_feature_schema(prepared, labels), warnings=warnings,
        started_at=started, finished_at=datetime.now().isoformat(timespec="seconds"),
        environment=environment_info(),
    )


# --------------------------------------------------------------------------
# Inference on new records
# --------------------------------------------------------------------------
def validate_new_records(df: pd.DataFrame, schema: dict[str, Any]) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Check new records against the trained schema.

    Returns (clean_frame, errors, notes). Errors block prediction; notes are
    informational (e.g. an unseen category).
    """
    errors: list[str] = []
    notes: list[str] = []
    frame = df.copy()
    frame.columns = [norm_col(c) for c in frame.columns]
    target = schema["target"]
    if target in frame.columns:
        errors.append(f"Remove the target column '{target}': new records must not include the answer.")
    features = [f["name"] for f in schema["features"]]
    missing = [c for c in features if c not in frame.columns]
    if missing:
        errors.append(f"Missing required feature columns: {missing}")
    ignored = [c for c in frame.columns if c not in features and c != target]
    if ignored:
        notes.append(f"Ignored columns not used by the model: {ignored}"
                     + (" (identifier columns are never used)" if any(is_identifier_name(c) for c in ignored) else ""))
    if errors:
        return frame, errors, notes
    out = pd.DataFrame(index=frame.index)
    for spec in schema["features"]:
        col = spec["name"]
        s = frame[col].map(lambda v: v.strip() if isinstance(v, str) else v).astype(object)
        s = s.mask(s == "")
        if spec["type"] == "numeric":
            num = pd.to_numeric(s, errors="coerce")
            bad = s.notna() & num.isna()
            if bad.any():
                rows = (bad[bad].index + 1).tolist()[:10]
                errors.append(f"'{col}' must be a number (problem in record(s) {rows}).")
            out[col] = num
        else:
            out[col] = s.astype(object)
            unseen = sorted(set(s.dropna().astype(str)) - set(spec["categories"]))
            if unseen:
                notes.append(f"'{col}' has values not seen in training {unseen[:5]}; the model treats them as unknown.")
    if len(out) == 0:
        errors.append("No records to classify.")
    return out, errors, notes


def predict_records(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Predicted class plus the forest's vote share for it (not a calibrated certainty)."""
    pred = model.predict(X)
    proba = model.predict_proba(X)
    return pd.DataFrame({
        "predicted_violation": pred,
        "model_vote_share": proba.max(axis=1).round(4),
    }, index=X.index)


def save_model(model: Pipeline, path: Path) -> None:
    joblib.dump(model, path)


def load_trusted_model(path: Path) -> Pipeline:
    """Load a model this program saved itself. Never call this on an uploaded file."""
    path = Path(path)
    if path.name != "12_model.joblib" or not path.exists():
        raise DatasetError("Only models saved by this program in an outputs/run_* folder can be loaded.")
    return joblib.load(path)
