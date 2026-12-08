"""Streamlit dashboard for Traffic Violation Behavior Classification Using Historical Records.

Run with:  python -m streamlit run app.py

Every number shown here is computed from the CSV the user loads; nothing is
prefilled. All modelling work is done by the shared engine in ``src/``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data import (
    DATASET_SOURCE,
    DEFAULT_ROWS,
    MAX_VALID_ROWS,
    MIN_VALID_ROWS,
    DatasetError,
    LoadedDataset,
    describe_all,
    guess_target,
    info_table,
    inspect_dataset,
    load_csv,
    mask_identifiers,
)
from src.modeling import RF_PARAMS, predict_records, validate_new_records
from src.pipeline import run_workflow
from src.preprocessing import RunConfig, post_outcome_columns, prepare_data
from src.reporting import (
    OUTPUT_FILES,
    chart_distribution,
    cleaned_export,
    data_dictionary,
    fig_to_png_bytes,
    make_zip,
    safe_preview,
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = Path(os.environ.get("TV_OUTPUT_DIR", PROJECT_DIR / "outputs"))
TITLE = "Traffic Violation Behavior Classification Using Historical Records"
PAGES = ["Overview", "Dataset", "Preprocessing", "Train model", "Evaluation", "Classify record", "Reports"]

st.set_page_config(page_title="Traffic Violation Classification", page_icon="🚦", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      h1, h2, h3 {color: #16325c;}
      .tv-banner {border-left: 6px solid #f2a600; background: #ffffff; padding: 0.9rem 1.1rem;
                  border-radius: 6px; margin-bottom: 1rem; box-shadow: 0 1px 2px rgba(0,0,0,0.06);}
      .tv-step {display:inline-block; padding: 0.15rem 0.55rem; border-radius: 999px; font-size: 0.82rem;
                margin: 0.1rem 0.15rem; border: 1px solid #c9d4e3; background: #ffffff; color: #16202e;}
      .tv-step.done {background: #1f4e8c; color: #ffffff; border-color: #1f4e8c;}
      div[data-testid="stMetric"] {background: #ffffff; border: 1px solid #e1e6ee; border-radius: 8px;
                                   padding: 0.6rem 0.8rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Session state and invalidation
# --------------------------------------------------------------------------
ss = st.session_state
for key, default in {"ds": None, "target": None, "target_confirmed": False, "n_rows": DEFAULT_ROWS,
                     "include_post": [], "prepared": None, "prepared_sig": None, "result": None,
                     "paths": None, "result_sig": None, "notice": None, "page": PAGES[0]}.items():
    ss.setdefault(key, default)


def current_config() -> RunConfig | None:
    if ss.ds is None or not ss.target or not ss.target_confirmed:
        return None
    return RunConfig(target=ss.target, n_rows=int(ss.n_rows), include_post_outcome=tuple(sorted(ss.include_post)))


def current_signature() -> str | None:
    cfg = current_config()
    return None if cfg is None else f"{ss.ds.data_key}|{cfg.signature()}"


def invalidate_stale() -> None:
    """Drop prepared data / results that no longer match the dataset, target or settings."""
    sig = current_signature()
    if ss.prepared is not None and ss.prepared_sig != sig:
        ss.prepared = None
        ss.prepared_sig = None
        ss.notice = "Dataset, target or settings changed: earlier preprocessing and model results were cleared."
    if ss.result is not None and ss.result_sig != sig:
        ss.result = None
        ss.paths = None
        ss.result_sig = None
        ss.notice = "Dataset, target or settings changed: earlier preprocessing and model results were cleared."


def reset_for_new_dataset(ds: LoadedDataset) -> None:
    ss.ds = ds
    ss.target = None
    ss.target_confirmed = False
    ss.include_post = []
    candidates = guess_target(list(ds.df.columns))
    ss.target_choice = candidates[0] if candidates else None
    invalidate_stale()


def status() -> dict[str, bool]:
    return {
        "loaded": ss.ds is not None,
        "target": current_config() is not None,
        "prepared": ss.prepared is not None,
        "trained": ss.result is not None,
    }


invalidate_stale()

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("#### 🚦 Traffic Violation Classification")
    st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    s = status()
    st.caption("Workflow progress")
    for label, done in [("Dataset loaded", s["loaded"]), ("Target confirmed", s["target"]),
                        ("Data prepared", s["prepared"]), ("Model trained", s["trained"])]:
        st.markdown(f"{':material/check_circle:' if done else ':material/radio_button_unchecked:'} {label}")
    if ss.ds is not None:
        st.caption(f"Dataset ID: `{ss.ds.data_key}`")
    if ss.result is not None:
        st.caption(f"Run ID: `{ss.result.run_id}`")
    st.divider()
    st.caption("Fundamentals of Data Mining 1 · National Teachers College · Mini-capstone")

if ss.notice:
    st.warning(ss.notice)
    ss.notice = None


def require(condition: bool, message: str) -> None:
    if not condition:
        st.info(message)
        st.stop()


def provenance_banner() -> None:
    st.markdown(
        f"<div class='tv-banner'><b>Data provenance:</b> {DATASET_SOURCE['synthetic_status']}</div>",
        unsafe_allow_html=True,
    )


def nice(name: str) -> str:
    """Readable label for a normalized column name."""
    return name.replace("_", " ").capitalize()


page = ss.page
st.title(page if page != "Overview" else TITLE)

# --------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------
if page == "Overview":
    st.write(
        "This system classifies the **recorded traffic violation category** of historical records with a "
        "Random Forest. The unit of analysis is a *record*, not a driver: the system does not predict a "
        "person's future offences, establish guilt, issue fines or identify dangerous drivers."
    )
    provenance_banner()
    st.markdown(f"**Dataset source:** [{DATASET_SOURCE['title']} - Kaggle]({DATASET_SOURCE['url']}) · "
                f"{DATASET_SOURCE['contributor']} · License: {DATASET_SOURCE['license']}")
    st.subheader("Workflow")
    steps = [("Upload", s["loaded"]), ("Inspect", s["loaded"]), ("Confirm target", s["target"]),
             ("Clean & sample", s["prepared"]), ("Split 80/20", s["prepared"]),
             ("Fit on training data", s["trained"]), ("Evaluate on test data", s["trained"]),
             ("Classify new records", s["trained"]), ("Export results", s["trained"])]
    st.markdown(" → ".join(f"<span class='tv-step {'done' if d else ''}'>{n}</span>" for n, d in steps),
                unsafe_allow_html=True)
    st.subheader("Current status")
    c1, c2, c3 = st.columns(3)
    if ss.ds is None:
        c1.metric("Dataset", "Not loaded")
    else:
        c1.metric("Dataset rows × columns", f"{ss.ds.raw_shape[0]:,} × {ss.ds.raw_shape[1]}")
    c2.metric("Target", ss.ds.column_map.get(ss.target, ss.target) if s["target"] else "Not confirmed")
    c3.metric("Model", "Trained" if s["trained"] else "Not trained")
    if ss.ds is None:
        st.info("Start on the **Dataset** page: upload the original Kaggle CSV.")

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
elif page == "Dataset":
    st.write("Load the original CSV downloaded from the Kaggle page. An uploaded file goes only to the machine running this app "
             "(your computer when run locally, Streamlit's server online). Run outputs are saved in that "
             "machine's outputs/ folder; online they are deleted when the app restarts.")
    tab_up, tab_local = st.tabs(["Upload CSV", "CSV in the data/ folder"])
    with tab_up:
        up = st.file_uploader("Choose the CSV file", type=["csv"], key="uploader")
        if up is not None and st.button("Load uploaded file", type="primary"):
            try:
                reset_for_new_dataset(load_csv(up.getvalue(), filename=up.name))
                st.rerun()
            except DatasetError as exc:
                st.error(str(exc))
    with tab_local:
        local_files = sorted(p.name for p in DATA_DIR.glob("*.csv"))
        if not local_files:
            st.caption("No CSV files in the data/ folder yet.")
        else:
            choice = st.selectbox("CSV file", local_files)
            if st.button("Load selected file"):
                try:
                    reset_for_new_dataset(load_csv(DATA_DIR / choice))
                    st.rerun()
                except DatasetError as exc:
                    st.error(str(exc))

    require(ss.ds is not None, "No dataset loaded yet.")
    ds: LoadedDataset = ss.ds
    info = inspect_dataset(ds)
    for w in ds.warnings:
        st.warning(w)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw rows", f"{ds.raw_shape[0]:,}")
    c2.metric("Raw columns", ds.raw_shape[1])
    c3.metric("Exact duplicate rows", f"{info['exact_duplicate_rows']:,}")
    n_placeholder = sum(c["placeholder_text"] for c in info["columns"])
    c4.metric("Blank cells / placeholder text", f"{int(ds.df.isna().sum().sum()):,} / {n_placeholder:,}",
              help="Placeholder text such as 'N/A' is converted to missing during cleaning.")
    if ds.raw_shape[0] < MIN_VALID_ROWS:
        st.error(f"The file has fewer than {MIN_VALID_ROWS:,} rows; the capstone minimum cannot be met.")

    st.subheader("Source, license and provenance")
    prov = pd.DataFrame([
        ("File name", ds.filename), ("SHA-256", ds.sha256), ("Size", f"{ds.size_bytes:,} bytes"),
        ("Encoding", ds.encoding), ("Kaggle page", DATASET_SOURCE["url"]),
        ("Contributor", DATASET_SOURCE["contributor"]), ("License", DATASET_SOURCE["license"]),
        ("Kaggle description", DATASET_SOURCE["described_records"]),
        ("Collection method", DATASET_SOURCE["collection_method"]),
        ("Real or synthetic", DATASET_SOURCE["synthetic_status"]),
        ("Metadata checked", DATASET_SOURCE["metadata_checked"]),
    ], columns=["Item", "Value"])
    st.dataframe(prov, hide_index=True, width="stretch")
    st.caption("The Kaggle rows describe the published dataset. They apply to this file only if it is the "
               "unmodified original download; record the SHA-256 above in your documentation.")

    st.subheader("First five rows (identifiers masked)")
    st.dataframe(safe_preview(ds.df.rename(columns=ds.column_map)), width="stretch")
    with st.expander("Column types, missing values and unique counts (df.info / isna().sum())", expanded=True):
        cols = pd.DataFrame(info["columns"])
        st.dataframe(cols, hide_index=True, width="stretch")
    with st.expander("Summary statistics (df.describe(include='all'))"):
        st.dataframe(describe_all(ds.df), width="stretch")
    with st.expander("df.info() equivalent"):
        st.dataframe(info_table(ds.df), hide_index=True, width="stretch")

    st.subheader("Target and sample size")
    columns = list(ds.df.columns)
    candidates = guess_target(columns)
    ordered = candidates + [c for c in columns if c not in candidates]
    st.caption("Suggested target candidates (please confirm): "
               + (", ".join(f"`{ds.column_map[c]}`" for c in candidates) if candidates else "none found"))
    if "target_choice" not in ss or ss.target_choice not in ordered:
        ss.target_choice = ordered[0] if candidates else None
    choice = st.selectbox("Target column (the violation category to classify)", ordered,
                          index=None if ss.target_choice is None else ordered.index(ss.target_choice),
                          format_func=lambda c: f"{ds.column_map[c]}  ({c})", placeholder="Select the target column")
    ss.target_choice = choice
    if choice is not None:
        vc = ds.df[choice].value_counts(dropna=False)
        st.markdown(f"**Class frequencies in the raw file for `{ds.column_map[choice]}`** "
                    f"({ds.df[choice].nunique():,} distinct values, {int(ds.df[choice].isna().sum()):,} missing)")
        st.dataframe(vc.rename("records").to_frame(), width="stretch", height=min(35 * (vc.size + 1) + 3, 400))
        if ds.df[choice].nunique() > 30:
            st.warning("This column has many distinct values; it may be an identifier rather than a category.")
    confirmed = st.checkbox("I confirm this is the correct target column", value=ss.target_confirmed and ss.target == choice,
                            disabled=choice is None)
    new_rows = st.number_input(f"Number of valid records to use ({MIN_VALID_ROWS:,}-{MAX_VALID_ROWS:,})",
                               min_value=MIN_VALID_ROWS, max_value=MAX_VALID_ROWS, value=int(ss.n_rows), step=100)
    post = post_outcome_columns(columns)
    new_post = ss.include_post
    if post:
        st.markdown("**Post-outcome fields** (recorded after the violation, e.g. fines or payment). "
                    "They are excluded by default because they may reveal the category. Include one only after "
                    "reviewing that it is known *before* the category is decided.")
        new_post = st.multiselect("Include these reviewed post-outcome fields", post, default=ss.include_post,
                                  format_func=lambda c: ds.column_map.get(c, c))
    if st.button("Save target and settings", type="primary", disabled=choice is None or not confirmed):
        ss.target, ss.target_confirmed, ss.n_rows, ss.include_post = choice, True, int(new_rows), list(new_post)
        invalidate_stale()
        st.rerun()
    if current_config() is not None:
        st.success(f"Target `{ds.column_map[ss.target]}` confirmed · {int(ss.n_rows):,} records requested. "
                   "Continue to **Preprocessing**.")

# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
elif page == "Preprocessing":
    require(ss.ds is not None, "Load a dataset on the Dataset page first.")
    require(current_config() is not None, "Confirm the target column on the Dataset page first.")
    ds = ss.ds
    st.write(
        "**Cleaning** (this page) applies fixed rules to the records: trimming text, converting placeholders to "
        "missing, removing duplicates and unlabeled rows, flagging impossible values and stratified sampling. "
        "**Fitted transformations** (median/most-frequent imputation, IQR capping, scaling, one-hot encoding) are "
        "learned later from the training split only, inside the model pipeline."
    )
    if st.button("Run cleaning and preparation", type="primary"):
        with st.spinner("Cleaning, sampling and splitting..."):
            try:
                ss.prepared = prepare_data(ds, current_config())
                ss.prepared_sig = current_signature()
                ss.result = None
                ss.paths = None
                ss.prep_error = None
            except DatasetError as exc:
                ss.prepared = None
                ss.prep_error = str(exc)
        st.rerun()  # refresh the sidebar progress
    if ss.get("prep_error"):
        st.error(ss.prep_error)
    require(ss.prepared is not None, "Click the button to run the cleaning steps.")
    p = ss.prepared
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw rows", f"{p.counts['raw_rows']:,}")
    c2.metric("Valid after cleaning", f"{p.counts['valid_rows_after_cleaning']:,}",
              delta=f"{p.counts['valid_rows_after_cleaning'] - p.counts['raw_rows']:,}")
    c3.metric("Records used", f"{p.counts['rows_used']:,}")
    c4.metric("Predictors kept", f"{p.counts['n_features']} of {p.counts['raw_columns'] - 1}")
    for w in p.warnings:
        st.warning(w)

    st.subheader("Preprocessing audit")
    st.dataframe(p.audit.to_frame(), hide_index=True, width="stretch")
    st.subheader("Feature inclusion / exclusion")
    st.dataframe(p.feature_decisions, hide_index=True, width="stretch")
    if p.engineered:
        st.caption("Engineered features: " + "; ".join(f"{e['created']} from `{e['source']}` ({e['reason']})"
                                                     for e in p.engineered))
    st.subheader("Data dictionary")
    st.dataframe(data_dictionary(ds, p), hide_index=True, width="stretch")

    st.subheader("Class balance before and after sampling")
    bal = pd.DataFrame({"before sampling": pd.Series(p.class_counts_before_sampling),
                        "after sampling": pd.Series(p.class_counts_after_sampling)}).fillna(0).astype(int)
    bal["share after"] = (bal["after sampling"] / bal["after sampling"].sum()).map("{:.1%}".format)
    left, right = st.columns([2, 3])
    left.dataframe(bal.sort_values("after sampling", ascending=False), width="stretch")
    right.image(fig_to_png_bytes(chart_distribution(p.class_counts_after_sampling, "Violation categories in the sample")))

    st.subheader("Cleaned records (preview)")
    export = cleaned_export(p)
    st.dataframe(mask_identifiers(export.head(20)), hide_index=True, width="stretch")
    st.caption("The cleaned file is readable data: blanks are still blank and values are not scaled or encoded; "
               "those steps are fitted on the training split inside the model.")
    st.download_button("Download cleaned records (CSV)", export.to_csv(index=False).encode("utf-8"),
                       file_name="02_cleaned_dataset.csv", mime="text/csv")

# --------------------------------------------------------------------------
# Train model
# --------------------------------------------------------------------------
elif page == "Train model":
    require(ss.prepared is not None, "Run the Preprocessing step first (it validates the data).")
    p = ss.prepared
    left, right = st.columns(2)
    with left:
        st.subheader("Random Forest settings (fixed)")
        settings = {**RF_PARAMS, "test_size": 0.20, "train_size": 0.80, "stratify": "target"}
        st.dataframe(pd.DataFrame({"parameter": list(settings), "value": [str(v) for v in settings.values()]}),
                     hide_index=True, width="stretch")
        st.caption("Baseline for comparison: DummyClassifier(strategy='most_frequent') on the same split.")
    with right:
        st.subheader("Data split")
        c1, c2 = st.columns(2)
        c1.metric("Training records", f"{p.counts['train_rows']:,}")
        c2.metric("Testing records", f"{p.counts['test_rows']:,}")
        st.caption(p.split_method)
        st.markdown(f"**Numeric features ({len(p.numeric_features)}):** {', '.join(p.numeric_features) or '-'}")
        st.markdown(f"**Categorical features ({len(p.categorical_features)}):** {', '.join(p.categorical_features) or '-'}")
    if st.button("Train Random Forest and evaluate", type="primary"):
        progress = st.progress(0, text="Fitting preprocessing and Random Forest on the training data...")
        try:
            result, paths = run_workflow(ss.ds, p.config, OUTPUT_DIR, prepared=p)
            progress.progress(100, text="Done")
            ss.result, ss.paths, ss.result_sig = result, paths, ss.prepared_sig
            ss.train_error = None
        except (DatasetError, ValueError) as exc:
            ss.train_error = f"Training failed: {exc}"
        st.rerun()  # refresh the sidebar progress
    if ss.get("train_error"):
        st.error(ss.train_error)
    if ss.result is not None:
        r = ss.result
        st.success(f"Model trained · run `{r.run_id}` · outputs saved in `outputs/{r.run_id}/`")
        c1, c2 = st.columns(2)
        c1.metric("Test accuracy", f"{r.metrics['accuracy']:.3f}")
        c2.metric("Baseline accuracy", f"{r.baseline_metrics['accuracy']:.3f}",
                  help=f"Always predicts '{r.baseline_metrics['predicted_class']}'")
        st.info("See the **Evaluation** page for full results.")

# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
elif page == "Evaluation":
    require(ss.result is not None, "Train the model first on the Train model page.")
    r = ss.result
    m, b = r.metrics, r.baseline_metrics
    cols = st.columns(4)
    for col, (key, name) in zip(cols, [("accuracy", "Accuracy"), ("macro_precision", "Macro precision"),
                                       ("macro_recall", "Macro recall"), ("macro_f1", "Macro F1")]):
        col.metric(name, f"{m[key]:.3f}", delta=f"{m[key] - b[key]:+.3f} vs baseline")
    st.caption("Macro averages give every violation category equal weight. Baseline = always predicting "
               f"'{b['predicted_class']}' (the most frequent training class).")
    for w in r.warnings:
        st.warning(w)
    left, right = st.columns(2)
    left.image(str(ss.paths["metrics_png"]))
    right.image(str(ss.paths["dist_png"]))
    st.subheader("Confusion matrix (rows = actual, columns = predicted)")
    left, right = st.columns([3, 2])
    left.image(str(ss.paths["cm_png"]))
    with right:
        st.markdown("**Most common misclassifications**")
        mis = r.misclassifications
        if mis.empty:
            st.write("No misclassifications in the test set.")
        else:
            st.dataframe(mis.head(10), hide_index=True, width="stretch")
    with st.expander("Confusion matrix counts as a table"):
        st.dataframe(r.confusion, width="stretch")
    st.subheader("Per-class report")
    st.dataframe(r.per_class.round(4), hide_index=True, width="stretch")
    with st.expander("Test-set predictions"):
        st.dataframe(r.predictions, hide_index=True, width="stretch")
    if not r.outlier_counts.empty:
        with st.expander("IQR outlier capping (bounds learned from training data)"):
            st.dataframe(r.outlier_counts, hide_index=True, width="stretch")

# --------------------------------------------------------------------------
# Classify record
# --------------------------------------------------------------------------
elif page == "Classify record":
    require(ss.result is not None, "Train the model first on the Train model page.")
    r = ss.result
    schema = r.feature_schema
    st.write("Enter values for the approved predictors only. Identifiers and the target are never requested.")
    st.caption("The vote share is the fraction of the 300 trees that chose the predicted category. "
               "It is not a calibrated probability or a certainty.")
    with st.form("single"):
        values = {}
        grid = st.columns(2)
        for i, spec in enumerate(schema["features"]):
            with grid[i % 2]:
                if spec["type"] == "numeric":
                    lo, hi, med = spec["train_min"], spec["train_max"], spec["train_median"]
                    step = 1.0 if spec["integer_valued"] else 0.1
                    values[spec["name"]] = st.number_input(
                        f"{nice(spec['name'])} (training range {lo:g} to {hi:g})", value=float(med if med is not None else 0),
                        step=step, format="%.0f" if spec["integer_valued"] else "%.2f")
                else:
                    cats = spec["categories"]
                    default = cats.index(spec["most_frequent"]) if spec["most_frequent"] in cats else 0
                    values[spec["name"]] = st.selectbox(nice(spec["name"]), cats, index=default)
        submitted = st.form_submit_button("Classify record", type="primary")
    if submitted:
        X, errors, notes = validate_new_records(pd.DataFrame([values]), schema)
        for e in errors:
            st.error(e)
        if not errors:
            out = predict_records(r.model, X)
            st.success(f"Predicted violation category: **{out.iloc[0]['predicted_violation']}**")
            st.caption(f"Model vote share: {out.iloc[0]['model_vote_share']:.1%} of trees")

    st.subheader("Batch classification (CSV without the target column)")
    batch = st.file_uploader("CSV with the feature columns", type=["csv"], key="batch")
    if batch is not None:
        try:
            bds = load_csv(batch.getvalue(), filename=batch.name)
            X, errors, notes = validate_new_records(bds.df, schema)
            for n in notes:
                st.info(n)
            for e in errors:
                st.error(e)
            if not errors:
                out = predict_records(r.model, X)
                result_df = pd.concat([mask_identifiers(bds.df.reset_index(drop=True)), out.reset_index(drop=True)], axis=1)
                st.dataframe(result_df, hide_index=True, width="stretch")
                st.download_button("Download predictions (CSV)", result_df.to_csv(index=False).encode("utf-8"),
                                   file_name=f"batch_predictions_{r.run_id}.csv", mime="text/csv")
        except DatasetError as exc:
            st.error(str(exc))

# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------
elif page == "Reports":
    require(ss.result is not None and ss.paths is not None, "No successful run yet, so there is nothing to report.")
    r, paths = ss.result, ss.paths
    st.markdown(f"**Run ID:** `{r.run_id}` · started {r.started_at} · finished {r.finished_at}")
    md = paths["results_md"].read_text(encoding="utf-8")
    st.markdown(md.replace("\n## ", "\n#### ").replace("# Results summary", "### Results summary", 1))
    st.subheader("Downloads")
    include_model = st.checkbox("Include the trained model (12_model.joblib) in the ZIP", value=False)
    st.download_button("Download all outputs (ZIP)", make_zip(paths, include_model=include_model),
                       file_name=f"{r.run_id}.zip", mime="application/zip", type="primary")
    mimes = {".csv": "text/csv", ".json": "application/json", ".png": "image/png", ".md": "text/markdown",
             ".joblib": "application/octet-stream"}
    grid = st.columns(2)
    for i, (key, name) in enumerate(OUTPUT_FILES.items()):
        path = paths[key]
        grid[i % 2].download_button(f"⬇ {name}", path.read_bytes(), file_name=name,
                                    mime=mimes.get(path.suffix, "application/octet-stream"), key=f"dl_{key}")
    with st.expander("Run summary (09_run_summary.json)"):
        st.json(json.loads(paths["summary"].read_text(encoding="utf-8")))
