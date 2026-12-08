"""Charts, exported files (01-14) and the ZIP bundle for one run."""

from __future__ import annotations

import hashlib
import io
import json
import math
import secrets
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # no GUI windows; safe for Streamlit and the CLI
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import DATASET_SOURCE, LoadedDataset, inspect_dataset, is_identifier_name  # noqa: E402
from .modeling import RF_PARAMS, RunResult, save_model  # noqa: E402

OUTPUT_FILES = {
    "inspection": "01_dataset_inspection.json",
    "cleaned": "02_cleaned_dataset.csv",
    "report": "03_classification_report.csv",
    "cm_csv": "04_confusion_matrix.csv",
    "cm_png": "05_confusion_matrix.png",
    "dist_png": "06_violation_distribution.png",
    "metrics_png": "07_model_metrics.png",
    "predictions": "08_test_predictions.csv",
    "summary": "09_run_summary.json",
    "audit": "10_preprocessing_audit.csv",
    "dictionary": "11_data_dictionary.csv",
    "model": "12_model.joblib",
    "schema": "13_feature_schema.json",
    "results_md": "14_results_summary.md",
}

# Chart palette (validated reference palette: slot 1 blue, slot 2 orange)
BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SEQ_BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


# --------------------------------------------------------------------------
# JSON helpers
# --------------------------------------------------------------------------
def json_safe(obj: Any) -> Any:
    """Convert numpy / pandas / non-finite values into plain JSON values."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


def write_json(data: Any, path: Path) -> None:
    path.write_text(json.dumps(json_safe(data), indent=2, ensure_ascii=False), encoding="utf-8")


def make_run_id(data_key: str, signature: str) -> str:
    """Unique run folder name: time, a fingerprint of data + settings, and a random part.

    The random part keeps two runs of the same data in the same second (a double click, or
    two visitors on a shared server) from colliding.
    """
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    digest = hashlib.sha1(f"{data_key}|{signature}".encode()).hexdigest()[:6]
    return f"run_{stamp}_{digest}_{secrets.token_hex(3)}"


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def _style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.set_axisbelow(True)


def chart_distribution(class_counts: dict[str, int], title: str) -> plt.Figure:
    """Horizontal bars, sorted by frequency, with a count on each bar."""
    items = sorted(class_counts.items(), key=lambda kv: (kv[1], kv[0]))
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(8, max(2.8, 0.42 * len(labels) + 1.2)), dpi=130)
    bars = ax.barh(labels, values, color=BLUE, height=0.62, edgecolor="white", linewidth=2)
    _style_axes(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    total = sum(values)
    for bar, v in zip(bars, values):
        ax.text(bar.get_width() + total * 0.004, bar.get_y() + bar.get_height() / 2,
                f"{v:,} ({v / total:.1%})", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, max(values) * 1.22)
    ax.set_xlabel("Number of records", color=INK_2, fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def chart_confusion(confusion: pd.DataFrame) -> plt.Figure:
    """Actual classes on rows, predicted on columns, counts in each cell."""
    from matplotlib.colors import LinearSegmentedColormap

    n = len(confusion)
    size = max(5.0, 0.62 * n + 2.6)
    fig, ax = plt.subplots(figsize=(size + 1.2, size), dpi=130)
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUES)
    values = confusion.to_numpy()
    im = ax.imshow(values, cmap=cmap, vmin=0, vmax=max(int(values.max()), 1))
    ax.set_xticks(range(n), labels=confusion.columns, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(n), labels=confusion.index, fontsize=8.5)
    ax.set_xlabel("Predicted category", color=INK_2)
    ax.set_ylabel("Actual category", color=INK_2)
    threshold = values.max() * 0.55
    for i in range(n):
        for j in range(n):
            v = int(values[i, j])
            ax.text(j, i, f"{v}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > threshold else INK,
                    fontweight="bold" if i == j else "normal")
    ax.set_title(f"Confusion matrix (test set, n = {int(values.sum()):,})", loc="left",
                 color=INK, fontsize=12, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.ax.tick_params(labelsize=8, colors=INK_2)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    return fig


def chart_metrics(metrics: dict[str, float], baseline: dict[str, float]) -> plt.Figure:
    """Random Forest vs majority-class baseline on the four required metrics (0-1 scale)."""
    names = [("accuracy", "Accuracy"), ("macro_precision", "Macro precision"),
             ("macro_recall", "Macro recall"), ("macro_f1", "Macro F1")]
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
    rf_vals = [metrics[k] for k, _ in names]
    base_vals = [baseline[k] for k, _ in names]
    b1 = ax.bar(x - w / 2 - 0.01, rf_vals, w, color=BLUE, label="Random Forest")
    b2 = ax.bar(x + w / 2 + 0.01, base_vals, w, color=ORANGE, label="Baseline (most frequent class)")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                    f"{bar.get_height():.3f}", ha="center", fontsize=8.5, color=INK)
    _style_axes(ax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x, labels=[n for _, n in names], fontsize=9.5)
    ax.set_ylabel("Score (0 to 1)", color=INK_2, fontsize=9)
    ax.set_title("Model evaluation on the held-out test set", loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncols=2)
    fig.tight_layout()
    return fig


def fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def _humanize(col: str) -> str:
    return col.replace("_", " ").strip().capitalize()


def data_dictionary(ds: LoadedDataset, prepared) -> pd.DataFrame:
    """One row per original column (and engineered column) with its modelling role."""
    target = prepared.config.target
    decisions = {r["column"]: r for r in prepared.feature_decisions.to_dict("records")}
    engineered_from = {}
    for e in prepared.engineered:
        for created in [c.strip() for c in e["created"].split(",")]:
            engineered_from[created] = e["source"]
    rows = []
    for col in ds.df.columns:
        raw = ds.df[col]
        if col == target:
            role, reason = "target (label to classify)", "confirmed by the user"
        elif col in decisions:
            d = decisions[col]
            role = d["role"] if d["decision"] == "included" else "excluded"
            reason = d["reason"]
        elif col in engineered_from.values():
            role, reason = "transformed", "replaced by engineered columns: " + ", ".join(
                k for k, v in engineered_from.items() if v == col)
        else:
            role, reason = "excluded", "not available after cleaning"
        rows.append({
            "original_name": ds.column_map.get(col, col),
            "normalized_name": col,
            "meaning": _humanize(col) + " (inferred from the header; confirm on the Kaggle page)",
            "type_after_cleaning": prepared.column_types.get(col, "text (transformed)"),
            "missing_in_raw_file": int(raw.isna().sum()),
            "unique_in_raw_file": int(raw.nunique(dropna=True)),
            "role": role,
            "decision_reason": reason,
        })
    for col, src in engineered_from.items():
        d = decisions.get(col, {"role": "excluded", "reason": "", "decision": "excluded"})
        rows.append({
            "original_name": f"(engineered from {ds.column_map.get(src, src)})",
            "normalized_name": col,
            "meaning": _humanize(col),
            "type_after_cleaning": "numeric",
            "missing_in_raw_file": "",
            "unique_in_raw_file": "",
            "role": d["role"] if d.get("decision") == "included" else "excluded",
            "decision_reason": d["reason"],
        })
    return pd.DataFrame(rows)


def full_audit(result: RunResult) -> pd.DataFrame:
    audit = result.prepared.audit.to_frame()
    extra = []
    for r in result.outlier_counts.to_dict("records"):
        extra.append({
            "step": "outliers (fitted on training)", "detail": "IQR capping (Q1-1.5*IQR, Q3+1.5*IQR)",
            "column": r["column"], "before": f"lower={r['lower_bound']:.4g}", "after": f"upper={r['upper_bound']:.4g}",
            "affected": f"train={r['capped_train']}, test={r['capped_test']}",
            "reason": "bounds learned from training data only" if r["capping_applied"]
            else "not capped: zero IQR or binary column",
        })
    return pd.concat([audit, pd.DataFrame(extra)], ignore_index=True)


def cleaned_export(p) -> pd.DataFrame:
    """Readable cleaned records: safe row number, approved features, target, split.

    These are cleaned but NOT imputed/scaled/encoded: those fitted transformations
    live inside the model pipeline.
    """
    out = p.cleaned[["source_row"] + p.features + [p.config.target]].copy()
    out.insert(1, "split", np.where(out.index.isin(p.train_idx), "train", "test"))
    return out


def run_summary(ds: LoadedDataset, result: RunResult) -> dict[str, Any]:
    p = result.prepared
    return {
        "run_id": result.run_id,
        "title": "Traffic Violation Behavior Classification Using Historical Records",
        "started_at": result.started_at,
        "finished_at": result.finished_at,
        "dataset": {"filename": ds.filename, "sha256": ds.sha256, "source": DATASET_SOURCE["url"],
                    "license": DATASET_SOURCE["license"], "synthetic_status": DATASET_SOURCE["synthetic_status"]},
        "target": p.config.target,
        "row_counts": p.counts,
        "class_counts_before_sampling": p.class_counts_before_sampling,
        "class_counts_after_sampling": p.class_counts_after_sampling,
        "split_method": p.split_method,
        "features": {"numeric": p.numeric_features, "categorical": p.categorical_features},
        "engineered_features": p.engineered,
        "model": {"algorithm": "RandomForestClassifier", "parameters": RF_PARAMS,
                  "preprocessing": {"numeric": "SimpleImputer(median) -> IQRClipper(k=1.5) -> StandardScaler",
                                    "categorical": "SimpleImputer(most_frequent) -> OneHotEncoder(handle_unknown='ignore')"}},
        "metrics": result.metrics,
        "baseline": result.baseline_metrics,
        "labels": result.labels,
        "warnings": result.warnings,
        "environment": result.environment,
        "seed": p.config.seed,
    }


def results_markdown(ds: LoadedDataset, result: RunResult) -> str:
    p = result.prepared
    m, b = result.metrics, result.baseline_metrics
    counts = p.class_counts_after_sampling
    most = max(counts, key=counts.get)
    least = min(counts, key=counts.get)
    per = result.per_class[result.per_class["class"].isin(result.labels)].sort_values("f1_score", ascending=False)
    mis = result.misclassifications.head(5)
    lines = [
        "# Results summary - Traffic Violation Behavior Classification Using Historical Records",
        "",
        f"- **Run ID:** `{result.run_id}`  ",
        f"- **Dataset file:** {ds.filename} (SHA-256 `{ds.sha256[:16]}...`)  ",
        f"- **Target:** `{p.config.target}`  ",
        f"- **Records:** {p.counts['raw_rows']:,} raw -> {p.counts['valid_rows_after_cleaning']:,} valid after cleaning -> "
        f"{p.counts['rows_used']:,} used ({p.counts['train_rows']:,} training / {p.counts['test_rows']:,} testing)  ",
        f"- **Predictors ({len(p.features)}):** {', '.join(p.features)}",
        "",
        "## Metrics on the held-out test set",
        "",
        "| Metric | Random Forest | Baseline (most frequent class) |",
        "|---|---|---|",
    ]
    for key, name in [("accuracy", "Accuracy"), ("macro_precision", "Macro precision"),
                      ("macro_recall", "Macro recall"), ("macro_f1", "Macro F1")]:
        lines.append(f"| {name} | {m[key]:.4f} | {b[key]:.4f} |")
    lines += [
        "",
        "Macro averages give every violation category equal weight, so a small category counts as much as a large one.",
        "",
        "## Interpretation",
        "",
        f"- Most frequent category in the sample: **{most}** ({counts[most]:,} records); least frequent: "
        f"**{least}** ({counts[least]:,}).",
        f"- Accuracy is {abs(m['accuracy'] - b['accuracy']) * 100:.1f} percentage points "
        f"{'above' if m['accuracy'] >= b['accuracy'] else 'below'} always predicting the most frequent class "
        f"('{b['predicted_class']}', {b['accuracy']:.1%}).",
    ]
    if len(per):
        lines.append(f"- Best-classified category (F1): **{per.iloc[0]['class']}** ({per.iloc[0]['f1_score']:.3f}); "
                     f"weakest: **{per.iloc[-1]['class']}** ({per.iloc[-1]['f1_score']:.3f}).")
    if len(mis):
        top = "; ".join(f"{r.actual} -> {r.predicted} ({r.count})" for r in mis.itertuples())
        lines.append(f"- Most common misclassifications (actual -> predicted): {top}.")
    if result.warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in result.warnings]
    lines += [
        "",
        "## Limitations",
        "",
        "- The unit of analysis is a recorded violation, not a driver. The model does not predict whether a person "
        "will offend, establish guilt or set fines.",
        f"- Data provenance: {DATASET_SOURCE['synthetic_status']}",
        "- Findings describe this dataset only and should not be generalized to all drivers in India or to the Philippines.",
        "- The model probability shown in the app is the share of trees voting for a class, not a calibrated certainty.",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Writing all outputs
# --------------------------------------------------------------------------
def write_outputs(ds: LoadedDataset, result: RunResult, output_dir: Path) -> dict[str, Path]:
    """Write files 01-14 into ``output_dir/<run_id>/`` and return their paths."""
    run_dir = Path(output_dir) / result.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    paths = {key: run_dir / name for key, name in OUTPUT_FILES.items()}

    inspection = inspect_dataset(ds)
    inspection["validation"] = {
        "target": result.prepared.config.target,
        "valid_rows_after_cleaning": result.prepared.counts["valid_rows_after_cleaning"],
        "minimum_required": result.prepared.config.min_rows,
        "passed": True,
    }
    write_json(inspection, paths["inspection"])
    cleaned_export(result.prepared).to_csv(paths["cleaned"], index=False)
    result.per_class.to_csv(paths["report"], index=False)
    result.confusion.to_csv(paths["cm_csv"])
    paths["cm_png"].write_bytes(fig_to_png_bytes(chart_confusion(result.confusion)))
    paths["dist_png"].write_bytes(fig_to_png_bytes(chart_distribution(
        result.prepared.class_counts_after_sampling, "Violation category distribution (records used)")))
    paths["metrics_png"].write_bytes(fig_to_png_bytes(chart_metrics(result.metrics, result.baseline_metrics)))
    result.predictions.to_csv(paths["predictions"], index=False)
    summary = run_summary(ds, result)
    summary["output_files"] = list(OUTPUT_FILES.values())
    write_json(summary, paths["summary"])
    full_audit(result).to_csv(paths["audit"], index=False)
    data_dictionary(ds, result.prepared).to_csv(paths["dictionary"], index=False)
    save_model(result.model, paths["model"])
    write_json({"run_id": result.run_id, **result.feature_schema}, paths["schema"])
    paths["results_md"].write_text(results_markdown(ds, result), encoding="utf-8")
    return paths


def make_zip(paths: dict[str, Path], include_model: bool = False) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for key, path in paths.items():
            if key == "model" and not include_model:
                continue
            zf.write(path, arcname=path.name)
    return buf.getvalue()


def safe_preview(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """First rows with identifier-like columns masked."""
    out = df.head(n).copy()
    for col in out.columns:
        if is_identifier_name(str(col)):
            out[col] = "*** masked ***"
    return out
