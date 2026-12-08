"""Row-level cleaning, sampling, train/test split and feature selection.

Two kinds of work happen in this project and are kept apart on purpose:

* **Cleaning (this module)** - deterministic rules that do not learn from the
  data distribution of the test set: trimming text, converting placeholders,
  removing duplicates and rows without a label, flagging impossible values.
  Feature *selection* rules that use statistics (missing %, constant columns,
  identifier-like cardinality, target proxies) are learned on the TRAINING
  split only and then applied unchanged to the test split and new records.
* **Fitted model transformations (modeling.py)** - imputation, IQR capping,
  scaling and one-hot encoding, fitted inside the sklearn Pipeline on the
  training split only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .data import (
    MAX_VALID_ROWS,
    MIN_VALID_ROWS,
    PLACEHOLDERS,
    RANDOM_STATE,
    DatasetError,
    LoadedDataset,
    clean_text,
    is_identifier_name,
)

MISSING_THRESHOLD = 0.60       # columns with more missing values are dropped
NUMERIC_PARSE_THRESHOLD = 0.95  # share of values that must parse as numbers
DATE_PARSE_THRESHOLD = 0.90
ID_LIKE_UNIQUE_RATIO = 0.50     # text column with more unique values than this share of rows
PROXY_PURITY = 0.95             # one column alone predicts the label this well -> proxy

# Fields that are usually recorded AFTER the violation category is decided
# (fines, payments, towing, court). They describe the outcome, not the event.
POST_OUTCOME_PATTERN = re.compile(
    r"(^|_)(fine|fines|penalty|penalties|amount|paid|payment|towed|tow|court|"
    r"challan|points|demerit|impound|impounded|arrest|arrested|settled|status_of_fine|comments|comment|remarks|notes)($|_)"
)

# Numeric columns whose values are labels, not quantities (never IQR-clipped).
CODE_PATTERN = re.compile(r"(^|_)(code|zip|pin|pincode|postal)($|_)")


class InsufficientDataError(DatasetError):
    """Fewer valid rows than the capstone minimum."""


class ClassSupportError(DatasetError):
    """A class has too few records to appear in both training and testing sets."""


@dataclass
class RunConfig:
    target: str
    n_rows: int = MAX_VALID_ROWS
    min_rows: int = MIN_VALID_ROWS
    max_rows: int = MAX_VALID_ROWS
    seed: int = RANDOM_STATE
    test_size: float = 0.20
    include_post_outcome: tuple[str, ...] = ()   # user-reviewed overrides

    def validate(self, columns: list[str] | None = None) -> None:
        if not (self.min_rows <= self.n_rows <= self.max_rows):
            raise DatasetError(
                f"Sample size must be between {self.min_rows:,} and {self.max_rows:,}; got {self.n_rows:,}."
            )
        if columns is not None and self.target not in columns:
            raise DatasetError(
                f"Target column '{self.target}' is not in the dataset. Available columns: {', '.join(columns)}"
            )

    def signature(self) -> str:
        return f"{self.target}|{self.n_rows}|{self.seed}|{self.test_size}|{','.join(sorted(self.include_post_outcome))}"


@dataclass
class AuditLog:
    rows: list[dict[str, Any]] = field(default_factory=list)

    def add(self, step: str, detail: str, column: str = "", before: Any = "", after: Any = "",
            affected: Any = "", reason: str = "") -> None:
        self.rows.append({"step": step, "detail": detail, "column": column, "before": before,
                          "after": after, "affected": affected, "reason": reason})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["step", "detail", "column", "before", "after", "affected", "reason"])


@dataclass
class PreparedData:
    """Everything needed to fit and evaluate a model, produced without fitting anything."""

    config: RunConfig
    cleaned: pd.DataFrame              # cleaned + sampled records (target + candidate columns + source_row)
    train_idx: pd.Index
    test_idx: pd.Index
    numeric_features: list[str]
    categorical_features: list[str]
    feature_decisions: pd.DataFrame    # column, decision, role, reason
    audit: AuditLog
    counts: dict[str, Any]
    class_counts_before_sampling: dict[str, int]
    class_counts_after_sampling: dict[str, int]
    split_method: str
    warnings: list[str]
    engineered: list[dict[str, str]]
    column_types: dict[str, str] = field(default_factory=dict)  # dtype after cleaning, all columns

    @property
    def features(self) -> list[str]:
        return self.numeric_features + self.categorical_features

    @property
    def X_train(self) -> pd.DataFrame:
        return self.cleaned.loc[self.train_idx, self.features]

    @property
    def X_test(self) -> pd.DataFrame:
        return self.cleaned.loc[self.test_idx, self.features]

    @property
    def y_train(self) -> pd.Series:
        return self.cleaned.loc[self.train_idx, self.config.target].astype(str)

    @property
    def y_test(self) -> pd.Series:
        return self.cleaned.loc[self.test_idx, self.config.target].astype(str)


# --------------------------------------------------------------------------
# Row-level cleaning helpers
# --------------------------------------------------------------------------
def _noise_rule(column: str) -> tuple[float | None, float | None, str] | None:
    """Field-specific plausibility rules chosen from the column name."""
    this_year = date.today().year
    c = column
    tokens = set(c.split("_"))
    if "age" in tokens:
        return 10, 100, "age must be between 10 and 100"
    if "year" in tokens and ("model" in tokens or "vehicle" in tokens or "manufacture" in tokens):
        return 1950, this_year + 1, f"vehicle year must be between 1950 and {this_year + 1}"
    if "hour" in tokens:
        return 0, 23, "hour must be between 0 and 23"
    if "speed" in tokens:
        return 0, 300, "speed must be between 0 and 300"
    if tokens & {"amount", "fine", "count", "previous", "prior", "violations", "limit", "points", "number"}:
        return 0, None, "value cannot be negative"
    return None


def _standardize_categories(series: pd.Series) -> tuple[pd.Series, dict[str, str]]:
    """Merge spellings that differ only by letter case into the most common spelling."""
    non_null = series.dropna()
    if non_null.empty:
        return series, {}
    counts = non_null.value_counts()
    mapping: dict[str, str] = {}
    for _, group in counts.groupby(lambda v: str(v).casefold()):
        if len(group) > 1:
            canonical = group.idxmax()
            for variant in group.index:
                if variant != canonical:
                    mapping[variant] = canonical
    if not mapping:
        return series, {}
    return series.replace(mapping), mapping


def clean_rows(ds: LoadedDataset, config: RunConfig, audit: AuditLog) -> tuple[pd.DataFrame, list[dict[str, str]], list[str]]:
    """Apply deterministic, row-level cleaning. Returns (clean_df, engineered_features, warnings)."""
    target = config.target
    warnings: list[str] = []
    df = ds.df.copy()
    df.insert(0, "source_row", np.arange(1, len(df) + 1))  # 1-based data row number in the CSV
    original_cols = [c for c in df.columns if c != "source_row"]
    audit.add("load", "Rows and columns read from the CSV", before=ds.raw_shape[0], after=ds.raw_shape[1],
              reason="before = rows, after = columns")

    # 1. Exact duplicate records (all original columns, raw values)
    n0 = len(df)
    df = df.loc[~df[original_cols].duplicated()].copy()
    audit.add("duplicates", "Exact duplicate records removed (raw values)", before=n0, after=len(df),
              affected=n0 - len(df), reason="identical rows would be counted twice")

    # 2. Text standardization and placeholders
    for col in original_cols:
        s = df[col]
        mask = s.notna()
        cleaned = s.where(~mask, s[mask].map(clean_text))
        changed = int((cleaned[mask] != s[mask]).sum())
        lowered = cleaned.where(~cleaned.notna(), cleaned.astype("string").str.casefold())
        is_placeholder = lowered.isin(PLACEHOLDERS) & cleaned.notna()
        n_ph = int(is_placeholder.sum())
        cleaned = cleaned.mask(is_placeholder, np.nan)
        df[col] = cleaned.astype(object)
        if changed:
            audit.add("text", "Extra spaces trimmed / collapsed", col, affected=changed,
                      reason="clean_text(): strip and collapse whitespace")
        if n_ph:
            audit.add("missing", "Placeholder text converted to missing", col, affected=n_ph,
                      reason=f"placeholders: {sorted(PLACEHOLDERS - {''})}")

    # 3. Drop rows without a target label (never impute the target)
    n0 = len(df)
    df = df.loc[df[target].notna()].copy()
    audit.add("missing", "Rows with missing target label removed", target, before=n0, after=len(df),
              affected=n0 - len(df), reason="the model needs a known label; the target is never imputed")

    # 4. Category spelling standardization (case-only variants)
    for col in original_cols:
        if df[col].dropna().map(lambda v: isinstance(v, str)).all():
            new, mapping = _standardize_categories(df[col])
            if mapping:
                df[col] = new
                audit.add("consistency", "Case-only spelling variants merged", col, affected=len(mapping),
                          reason="; ".join(f"'{k}' -> '{v}'" for k, v in list(mapping.items())[:10]))

    # 5. Type conversion, date/time features and noise rules
    engineered: list[dict[str, str]] = []
    for col in original_cols:
        if col == target or is_identifier_name(col):
            continue
        s = df[col]
        non_null = s.dropna()
        if non_null.empty:
            continue
        tokens = set(col.split("_"))
        numeric = pd.to_numeric(non_null, errors="coerce")
        parse_rate = float(numeric.notna().mean())
        if parse_rate >= NUMERIC_PARSE_THRESHOLD:
            full = pd.to_numeric(s, errors="coerce")
            bad = int(s.notna().sum() - full.notna().sum())
            df[col] = full
            audit.add("types", "Converted numeric-looking text to numbers", col, affected=int(full.notna().sum()),
                      reason=f"{parse_rate:.1%} of values parsed as numbers")
            if bad:
                audit.add("noise", "Unparseable values in numeric column set to missing", col, affected=bad,
                          reason="malformed numeric text")
            rule = _noise_rule(col)
            if rule:
                low, high, text = rule
                invalid = pd.Series(False, index=df.index)
                if low is not None:
                    invalid |= df[col] < low
                if high is not None:
                    invalid |= df[col] > high
                n_bad = int(invalid.sum())
                if n_bad:
                    df.loc[invalid, col] = np.nan
                audit.add("noise", "Impossible values set to missing", col, affected=n_bad, reason=text)
            continue
        if tokens & {"date", "datetime", "timestamp"}:
            parsed = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=False)
            rate = float(parsed.notna().sum() / max(s.notna().sum(), 1))
            if rate >= DATE_PARSE_THRESHOLD:
                df[f"{col}_month"] = parsed.dt.month.astype(float)
                df[f"{col}_dayofweek"] = parsed.dt.day_of_week.astype(float)
                df = df.drop(columns=[col])
                engineered.append({"source": col, "created": f"{col}_month, {col}_dayofweek",
                                   "reason": "month and day of week can relate to enforcement patterns; the raw date itself does not generalize"})
                audit.add("feature engineering", "Date split into month and day of week", col,
                          affected=int(parsed.notna().sum()), reason=f"{rate:.1%} of dates parsed; unparseable dates -> missing")
            continue
        if "time" in tokens:
            parsed = pd.to_datetime(s, errors="coerce", format="mixed")
            rate = float(parsed.notna().sum() / max(s.notna().sum(), 1))
            if rate >= DATE_PARSE_THRESHOLD:
                df[f"{col}_hour"] = parsed.dt.hour.astype(float)
                df = df.drop(columns=[col])
                engineered.append({"source": col, "created": f"{col}_hour",
                                   "reason": "hour of day can relate to the kind of violation recorded"})
                audit.add("feature engineering", "Time converted to hour of day", col,
                          affected=int(parsed.notna().sum()), reason=f"{rate:.1%} of times parsed; unparseable times -> missing")

    # 6. Duplicates again after normalization
    compare_cols = [c for c in df.columns if c != "source_row"]
    n0 = len(df)
    df = df.loc[~df[compare_cols].duplicated()].copy()
    audit.add("duplicates", "Duplicate records removed after normalization", before=n0, after=len(df),
              affected=n0 - len(df), reason="rows identical once spaces/case/placeholders were standardized")

    if df[target].nunique() < 2:
        raise DatasetError(f"Target '{target}' has fewer than two classes after cleaning; it cannot be classified.")
    return df, engineered, warnings


# --------------------------------------------------------------------------
# Sampling and splitting
# --------------------------------------------------------------------------
def stratified_sample(df: pd.DataFrame, target: str, n_rows: int, seed: int) -> pd.DataFrame:
    """Proportional (largest-remainder) per-class sample; deterministic for a seed."""
    if len(df) <= n_rows:
        return df.copy()
    counts = df[target].value_counts()
    exact = counts / counts.sum() * n_rows
    alloc = np.floor(exact).astype(int)
    remainder = n_rows - int(alloc.sum())
    order = (exact - alloc).sort_values(ascending=False, kind="mergesort").index
    for label in order[:remainder]:
        alloc[label] += 1
    rng = np.random.RandomState(seed)
    parts = []
    for label in sorted(counts.index, key=str):
        idx = df.index[df[target] == label]
        take = int(min(alloc[label], len(idx)))
        parts.append(rng.choice(idx, size=take, replace=False))
    chosen = np.sort(np.concatenate(parts))
    return df.loc[chosen].copy()


def check_class_support(y: pd.Series, test_size: float) -> None:
    counts = y.value_counts()
    too_small = counts[counts < 2]
    if len(too_small):
        raise ClassSupportError(
            "These classes have fewer than 2 records, so they cannot appear in both the training "
            f"and testing sets: {dict(too_small)}. Choose a different target column, or (with your "
            "instructor's approval) document a justified merge of these categories before running."
        )
    n_test = int(np.ceil(len(y) * test_size))
    if n_test < len(counts):
        raise ClassSupportError(
            f"The test set ({n_test} rows) is smaller than the number of classes ({len(counts)})."
        )


def split_indices(df: pd.DataFrame, target: str, candidate_features: list[str], config: RunConfig,
                  audit: AuditLog) -> tuple[pd.Index, pd.Index, str, list[str]]:
    """Stratified 80/20 split, switching to a group-aware split if identical
    feature rows exist (so the same feature row never sits in both sets)."""
    warnings: list[str] = []
    y = df[target].astype(str)
    check_class_support(y, config.test_size)
    if candidate_features:
        groups = pd.util.hash_pandas_object(df[candidate_features], index=False)
    else:
        groups = pd.Series(0, index=df.index)
    n_repeat = int(groups.duplicated(keep=False).sum())
    if n_repeat == 0:
        train_idx, test_idx = train_test_split(df.index, test_size=config.test_size,
                                               random_state=config.seed, stratify=y)
        method = "stratified train_test_split (test_size=0.20, random_state=42, stratify=target)"
        audit.add("split", "Repeated feature rows checked", affected=0,
                  reason="no identical predictor rows, standard stratified split used")
    else:
        n_splits = int(round(1 / config.test_size))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.seed)
        codes = pd.factorize(groups)[0]
        tr, te = next(sgkf.split(np.zeros(len(df)), y.values, codes))
        train_idx, test_idx = df.index[tr], df.index[te]
        method = (f"group-aware stratified split (StratifiedGroupKFold, {n_splits} folds, first fold = test, "
                  "random_state=42) because identical predictor rows were found")
        msg = (f"{n_repeat} records share an identical predictor row with another record. They were kept together "
               "in one partition so the test set stays independent (methodological deviation from a plain split).")
        warnings.append(msg)
        audit.add("split", "Repeated feature rows kept in the same partition", affected=n_repeat, reason=msg)

    train_idx, test_idx = pd.Index(sorted(train_idx)), pd.Index(sorted(test_idx))
    assert len(train_idx.intersection(test_idx)) == 0, "train/test overlap"
    missing_in_test = set(y.loc[train_idx]) - set(y.loc[test_idx])
    missing_in_train = set(y.loc[test_idx]) - set(y.loc[train_idx])
    if missing_in_train:
        raise ClassSupportError(f"Classes only present in the test set: {sorted(missing_in_train)}")
    if missing_in_test:
        warnings.append(f"Classes with no test records (they cannot be evaluated): {sorted(missing_in_test)}")
    audit.add("split", "Training / testing records", before=len(train_idx), after=len(test_idx),
              reason=method)
    return train_idx, test_idx, method, warnings


# --------------------------------------------------------------------------
# Feature selection (statistics learned on the training split only)
# --------------------------------------------------------------------------
def _purity(x: pd.Series, y: pd.Series) -> float:
    """Share of records whose label equals the most common label for their value of x."""
    keys = x.astype(object).where(x.notna(), "<missing>").map(str)
    frame = pd.DataFrame({"x": keys.values, "y": y.values})
    top = frame.groupby("x")["y"].agg(lambda s: s.value_counts().iloc[0])
    return float(top.sum() / len(frame))


def select_features(train: pd.DataFrame, y_train: pd.Series, candidates: list[str],
                    include_post_outcome: tuple[str, ...]) -> tuple[list[str], list[str], list[dict[str, str]]]:
    """Decide which candidate columns become predictors. Returns (numeric, categorical, decisions)."""
    decisions: list[dict[str, str]] = []
    keep: list[str] = []
    n = len(train)
    majority = float(y_train.value_counts(normalize=True).iloc[0])
    target_values = y_train.astype(str).str.casefold().values

    for col in candidates:
        s = train[col]
        missing = float(s.isna().mean())
        unique = int(s.nunique(dropna=True))
        is_num = pd.api.types.is_numeric_dtype(s)
        reason = ""
        if missing > MISSING_THRESHOLD:
            reason = f"{missing:.0%} missing in training data (limit {MISSING_THRESHOLD:.0%})"
        elif unique <= 1:
            reason = "constant column (one value or empty)"
        elif s.notna().all() and (s.astype(str).str.casefold().values == target_values).all():
            reason = "exact copy of the target"
        elif not is_num and unique > ID_LIKE_UNIQUE_RATIO * n:
            reason = f"identifier-like text: {unique} distinct values in {n} training rows"
        elif is_num and unique == n and s.dropna().is_monotonic_increasing and \
                np.allclose(s.dropna() % 1, 0):
            reason = "sequential record number (identifier)"
        else:
            # Duplicate / redundant column check against already-kept columns
            for other in keep:
                if train[other].astype(str).equals(s.astype(str)):
                    reason = f"exact duplicate of '{other}'"
                    break
                if not is_num and not pd.api.types.is_numeric_dtype(train[other]) and \
                        train[other].nunique() == unique and \
                        pd.crosstab(train[other], s).astype(bool).sum(axis=1).max() == 1:
                    reason = f"redundant: one-to-one recoding of '{other}'"
                    break
        if not reason:
            values_for_purity = s if (not is_num or unique <= 50) else pd.qcut(s.rank(method="first"), 10, labels=False)
            purity = _purity(values_for_purity, y_train)
            if purity >= PROXY_PURITY and purity - majority >= 0.20:
                reason = (f"suspected target proxy: this column alone matches the label for {purity:.1%} of "
                          "training records (leakage review)")
        if not reason and POST_OUTCOME_PATTERN.search(col) and col not in include_post_outcome:
            reason = ("post-outcome field (fines, penalty points, payment, towing, court and officer notes are "
                      "recorded after the violation is decided); excluded unless reviewed and explicitly included")
        if reason:
            decisions.append({"column": col, "decision": "excluded", "role": "-", "reason": reason})
        else:
            keep.append(col)

    numeric, categorical = [], []
    for col in keep:
        s = train[col]
        if pd.api.types.is_numeric_dtype(s) and not CODE_PATTERN.search(col):
            numeric.append(col)
            role, why = "numeric predictor", "median imputation -> IQR capping -> standard scaling"
        else:
            categorical.append(col)
            role, why = "categorical predictor", "most-frequent imputation -> one-hot encoding"
        note = ""
        if col in include_post_outcome:
            note = " (post-outcome field included after user review)"
        decisions.append({"column": col, "decision": "included", "role": role, "reason": why + note})
    return numeric, categorical, decisions


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def prepare_data(ds: LoadedDataset, config: RunConfig) -> PreparedData:
    """Clean, sample, split and select features. Fits no model component."""
    config.validate(list(ds.df.columns))
    audit = AuditLog()
    target = config.target
    df, engineered, warnings = clean_rows(ds, config, audit)

    valid = len(df)
    before_counts = {str(k): int(v) for k, v in df[target].value_counts().items()}
    if valid < config.min_rows:
        raise InsufficientDataError(
            f"Only {valid:,} valid records remain after cleaning; the capstone requires at least "
            f"{config.min_rows:,}. Records are never padded or duplicated to reach the minimum."
        )
    n_use = min(config.n_rows, valid)
    if n_use < config.n_rows:
        warnings.append(f"Requested {config.n_rows:,} rows but only {valid:,} valid records exist; all are used.")
    sampled = stratified_sample(df, target, n_use, config.seed)
    after_counts = {str(k): int(v) for k, v in sampled[target].value_counts().items()}
    audit.add("sampling", "Stratified sample (seed 42) taken after cleaning", before=valid, after=len(sampled),
              reason="class proportions preserved by proportional allocation per class")

    # Name-based exclusions (no statistics needed)
    name_decisions: list[dict[str, str]] = []
    candidates: list[str] = []
    for col in sampled.columns:
        if col in ("source_row", target):
            continue
        if is_identifier_name(col):
            name_decisions.append({"column": col, "decision": "excluded", "role": "-",
                                   "reason": "direct identifier (name/ID/number); masked in previews and never a predictor"})
        else:
            candidates.append(col)

    train_idx, test_idx, method, split_warnings = split_indices(sampled, target, candidates, config, audit)
    warnings.extend(split_warnings)

    y_train = sampled.loc[train_idx, target].astype(str)
    numeric, categorical, decisions = select_features(sampled.loc[train_idx], y_train, candidates,
                                                      config.include_post_outcome)
    decisions = name_decisions + decisions
    for d in decisions:
        if d["decision"] == "excluded":
            audit.add("feature selection", "Column excluded", d["column"], reason=d["reason"])
    if not numeric and not categorical:
        raise DatasetError(
            "No meaningful predictor columns remain after removing identifiers, target copies, "
            "post-outcome and leakage fields. A model would be misleading, so training stops here."
        )

    imbalance = max(after_counts.values()) / max(min(after_counts.values()), 1)
    if imbalance > 3:
        warnings.append(f"Class imbalance: the largest class is {imbalance:.1f}x the smallest. "
                        "Macro-averaged metrics and class_weight='balanced' are used for this reason.")

    keep_cols = ["source_row", target] + numeric + categorical
    cleaned = sampled[keep_cols].copy()
    counts = {
        "raw_rows": ds.raw_shape[0],
        "raw_columns": ds.raw_shape[1],
        "valid_rows_after_cleaning": valid,
        "rows_used": len(sampled),
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "n_classes": int(sampled[target].nunique()),
        "n_features": len(numeric) + len(categorical),
    }
    return PreparedData(
        config=config, cleaned=cleaned, train_idx=train_idx, test_idx=test_idx,
        numeric_features=numeric, categorical_features=categorical,
        feature_decisions=pd.DataFrame(decisions, columns=["column", "decision", "role", "reason"]),
        audit=audit, counts=counts, class_counts_before_sampling=before_counts,
        class_counts_after_sampling=after_counts, split_method=method, warnings=warnings,
        engineered=engineered,
        column_types={c: ("numeric" if pd.api.types.is_numeric_dtype(sampled[c]) else "text")
                      for c in sampled.columns},
    )


def post_outcome_columns(columns: list[str]) -> list[str]:
    """Columns that match the post-outcome name pattern (for the review checkbox)."""
    return [c for c in columns if POST_OUTCOME_PATTERN.search(c) and not is_identifier_name(c)]
