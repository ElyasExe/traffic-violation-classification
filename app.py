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
INCLUDED_CSV = Path(os.environ.get("TV_INCLUDED_CSV", DATA_DIR / "Indian_Traffic_Violations.csv"))
TITLE = "Traffic Violation Behavior Classification"
PAGES = ["Overview", "Dataset", "Preprocessing", "Train model", "Evaluation", "Classify record", "Reports"]

# Readable names for the features the program creates from date/time columns.
ENGINEERED_LABELS = {
    "date_month": "Month (1-12)",
    "date_dayofweek": "Day of week (0 = Monday ... 6 = Sunday)",
    "time_hour": "Hour of day (0-23)",
}

st.set_page_config(page_title="Traffic Violation Classification", page_icon="🚦", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1150px;}
      h1, h2, h3 {color: #16325c;}
      div[data-testid="stMetric"] {background: #ffffff; border: 1px solid #e1e6ee; border-radius: 10px;
                                   padding: 0.7rem 0.9rem;}
      .tv-lead {font-size: 1.08rem; color: #3b4a5e; margin-bottom: 0.6rem;}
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
    cleared = False
    if ss.prepared is not None and ss.prepared_sig != sig:
        ss.prepared, ss.prepared_sig = None, None
        cleared = True
    if ss.result is not None and ss.result_sig != sig:
        ss.result, ss.paths, ss.result_sig = None, None, None
        cleared = True
    if cleared:
        ss.notice = "The dataset, target or settings changed, so the earlier results were cleared."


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


def go_to(page: str) -> None:
    """Button callback: switch page (runs before the sidebar radio is drawn)."""
    ss.page = page


def next_step(page: str, label: str | None = None) -> None:
    st.button(label or f"Next: {page} →", type="primary", on_click=go_to, args=(page,), key=f"next_{page}")


def run_everything() -> None:
    """One-click analysis of the included Kaggle CSV with its single suggested target (button callback)."""
    with st.spinner("Loading, cleaning, training 300 trees and evaluating... (about half a minute)"):
        _run_everything()


def _run_everything() -> None:
    try:
        ds = load_csv(INCLUDED_CSV)
        candidates = guess_target(list(ds.df.columns))
        if len(candidates) != 1:
            raise DatasetError("Could not pick the target column automatically; use the step-by-step pages.")
        reset_for_new_dataset(ds)
        ss.target, ss.target_confirmed, ss.n_rows, ss.include_post = candidates[0], True, DEFAULT_ROWS, []
        ss.prepared = prepare_data(ds, current_config())
        ss.prepared_sig = current_signature()
        result, paths = run_workflow(ds, ss.prepared.config, OUTPUT_DIR, prepared=ss.prepared)
        ss.result, ss.paths, ss.result_sig = result, paths, ss.prepared_sig
        ss.notice = None
        ss.quick_error = None
        ss.page = "Evaluation"
    except (DatasetError, ValueError) as exc:
        ss.quick_error = str(exc)


def label_for(name: str) -> str:
    """Readable label for a normalized column name (original header when known)."""
    if name in ENGINEERED_LABELS:
        return ENGINEERED_LABELS[name]
    original = ss.ds.column_map.get(name, name) if ss.ds is not None else name
    return original.replace("_", " ")


invalidate_stale()

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
s = status()
PAGE_DONE = {"Dataset": s["target"], "Preprocessing": s["prepared"], "Train model": s["trained"]}
PAGE_LOCKED = {"Preprocessing": not s["target"], "Train model": not s["prepared"],
               "Evaluation": not s["trained"], "Classify record": not s["trained"], "Reports": not s["trained"]}


def page_label(page: str) -> str:
    if page == "Overview":
        return "🏠  Overview"
    number = PAGES.index(page)
    mark = "✅" if PAGE_DONE.get(page) else ("🔒" if PAGE_LOCKED.get(page) else "▫️")
    return f"{mark}  {number}. {page}"


with st.sidebar:
    st.markdown("### 🚦 Traffic Violation Classification")
    st.radio("Navigate", PAGES, key="page", format_func=page_label, label_visibility="collapsed")
    done = sum(s.values())
    st.progress(done / 4, text=f"{done} of 4 steps done")
    st.caption("🔒 = finish the earlier step first")
    st.divider()
    st.caption("Fundamentals of Data Mining 1 · National Teachers College · Mini-capstone")
    if ss.result is not None:
        st.caption(f"Run `{ss.result.run_id}`")

if ss.notice:
    st.warning(ss.notice)
    ss.notice = None


def require(condition: bool, message: str, page: str | None = None) -> None:
    """Stop the page with guidance (and a button to the step that is missing)."""
    if not condition:
        st.info(message)
        if page:
            st.button(f"Go to {page}", on_click=go_to, args=(page,), key=f"goto_{page}")
        st.stop()


page = ss.page

# --------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------
if page == "Overview":
    st.title(TITLE)
    st.markdown(
        "<div class='tv-lead'>Can the details of a traffic violation record (vehicle, driver, road, weather, time) "
        "tell us which <b>type of violation</b> was recorded? This app trains a Random Forest on historical "
        "records and checks how well it does on records it has never seen.</div>",
        unsafe_allow_html=True,
    )

    if INCLUDED_CSV.exists():
        with st.container(border=True):
            st.markdown("#### ⚡ Quick start")
            st.write("Run the whole analysis on the included Kaggle dataset (4,000 records, target "
                     "`Violation_Type`) with one click. It takes about half a minute.")
            st.button("Run the full analysis", type="primary", on_click=run_everything)
            if ss.get("quick_error"):
                st.error(ss.quick_error)
            st.caption("Prefer to see each step? Use **1. Dataset** in the sidebar.")

    st.subheader("How it works")
    c1, c2, c3, c4 = st.columns(4)
    with c1.container(border=True):
        st.markdown("**1. Dataset**")
        st.caption("Load the CSV and confirm which column holds the violation type.")
    with c2.container(border=True):
        st.markdown("**2. Preprocessing**")
        st.caption("Clean the records and remove columns that would give the answer away.")
    with c3.container(border=True):
        st.markdown("**3. Train model**")
        st.caption("Learn from 80% of the records with a 300-tree Random Forest.")
    with c4.container(border=True):
        st.markdown("**4. Evaluation**")
        st.caption("Test on the other 20% and compare with simple guessing.")

    st.subheader("Good to know")
    st.markdown(
        "- The unit of analysis is a **record**, not a driver. The app does not predict anyone's future "
        "offences, establish guilt, issue fines or identify dangerous drivers.\n"
        f"- Data: [{DATASET_SOURCE['title']}]({DATASET_SOURCE['url']}) on Kaggle by "
        f"{DATASET_SOURCE['contributor']}. License: {DATASET_SOURCE['license']}.\n"
        "- The contributor does not say whether the records are real, and they **look randomly generated**, "
        "so a low score is an expected, honest result."
    )
    with st.expander("Why we think the data is randomly generated"):
        st.write(DATASET_SOURCE["synthetic_status"])

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
elif page == "Dataset":
    st.title("1. Dataset")
    st.markdown("<div class='tv-lead'>Load the records, look them over, then confirm which column is the "
                "violation type.</div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("**Choose a data file**")
        local_files = sorted(p.name for p in DATA_DIR.glob("*.csv"))
        left, right = st.columns(2)
        with left:
            if local_files:
                choice = st.selectbox("Included file", local_files)
                if st.button("Use this file", type="primary"):
                    try:
                        reset_for_new_dataset(load_csv(DATA_DIR / choice))
                        st.rerun()
                    except DatasetError as exc:
                        st.error(str(exc))
            else:
                st.caption("No CSV files in the data/ folder.")
        with right:
            up = st.file_uploader("Or upload your own CSV", type=["csv"], key="uploader")
            if up is not None and st.button("Load uploaded file"):
                try:
                    reset_for_new_dataset(load_csv(up.getvalue(), filename=up.name))
                    st.rerun()
                except DatasetError as exc:
                    st.error(str(exc))
        st.caption("An uploaded file goes only to the machine running this app (your computer when run locally, "
                   "Streamlit's server online). Online, run outputs are deleted when the app restarts.")

    require(ss.ds is not None, "No dataset loaded yet. Choose a file above.")
    ds: LoadedDataset = ss.ds
    info = inspect_dataset(ds)
    for w in ds.warnings:
        st.warning(w)

    st.subheader(f"📄 {ds.filename}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records (rows)", f"{ds.raw_shape[0]:,}")
    c2.metric("Columns", ds.raw_shape[1])
    c3.metric("Duplicate rows", f"{info['exact_duplicate_rows']:,}")
    n_placeholder = sum(c["placeholder_text"] for c in info["columns"])
    c4.metric("Blank cells / placeholder text", f"{int(ds.df.isna().sum().sum()):,} / {n_placeholder:,}",
              help="Placeholder text such as 'N/A' is converted to missing during cleaning.")
    if ds.raw_shape[0] < MIN_VALID_ROWS:
        st.error(f"The file has fewer than {MIN_VALID_ROWS:,} rows; the capstone minimum cannot be met.")

    st.markdown("**First five rows** (identifiers masked)")
    st.dataframe(safe_preview(ds.df.rename(columns=ds.column_map)), width="stretch")

    with st.expander("Inspect the data: columns, missing values, statistics"):
        t1, t2, t3, t4 = st.tabs(["Columns & missing values", "Summary statistics", "df.info()", "Source & license"])
        with t1:
            st.dataframe(pd.DataFrame(info["columns"]), hide_index=True, width="stretch")
        with t2:
            st.dataframe(describe_all(ds.df), width="stretch")
        with t3:
            st.dataframe(info_table(ds.df), hide_index=True, width="stretch")
        with t4:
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
                       "unmodified original download; record the SHA-256 in your documentation.")

    st.subheader("🎯 Confirm the target column")
    columns = list(ds.df.columns)
    candidates = guess_target(columns)
    ordered = candidates + [c for c in columns if c not in candidates]
    if "target_choice" not in ss or ss.target_choice not in ordered:
        ss.target_choice = ordered[0] if candidates else None
    with st.container(border=True):
        left, right = st.columns([1, 1])
        with left:
            choice = st.selectbox(
                "Target column (the violation category to classify)", ordered,
                index=None if ss.target_choice is None else ordered.index(ss.target_choice),
                format_func=lambda c: ds.column_map[c] + ("  (suggested)" if c in candidates else ""),
                placeholder="Select the target column")
            ss.target_choice = choice
            post = post_outcome_columns(columns)
            with st.expander("Advanced settings"):
                new_rows = st.number_input(f"Number of valid records to use ({MIN_VALID_ROWS:,}-{MAX_VALID_ROWS:,})",
                                           min_value=MIN_VALID_ROWS, max_value=MAX_VALID_ROWS,
                                           value=int(ss.n_rows), step=100)
                new_post = ss.include_post
                if post:
                    st.caption("Post-outcome fields (fines, payment, towing, court, notes) are recorded after the "
                               "violation is decided, so they are left out by default: they could give the answer away.")
                    new_post = st.multiselect("Include these reviewed post-outcome fields", post,
                                              default=ss.include_post, format_func=lambda c: ds.column_map.get(c, c))
        with right:
            if choice is not None:
                vc = ds.df[choice].value_counts(dropna=False)
                st.caption(f"{ds.df[choice].nunique():,} categories, {int(ds.df[choice].isna().sum()):,} missing")
                st.dataframe(vc.rename("records").to_frame(), width="stretch",
                             height=min(35 * (vc.size + 1) + 3, 300))
                if ds.df[choice].nunique() > 30:
                    st.warning("This column has many distinct values; it may be an identifier rather than a category.")
        if st.button("Confirm target and settings", type="primary", disabled=choice is None):
            ss.target, ss.target_confirmed, ss.n_rows, ss.include_post = choice, True, int(new_rows), list(new_post)
            invalidate_stale()
            st.rerun()
    if current_config() is not None:
        st.success(f"Target `{ds.column_map[ss.target]}` confirmed · {int(ss.n_rows):,} records will be used.")
        next_step("Preprocessing")

# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
elif page == "Preprocessing":
    st.title("2. Preprocessing")
    require(current_config() is not None, "First load a dataset and confirm the target column.", "Dataset")
    ds = ss.ds
    st.markdown("<div class='tv-lead'>Clean the records and decide which columns the model may use.</div>",
                unsafe_allow_html=True)
    with st.expander("What happens in this step"):
        st.markdown(
            "- Trim text and turn placeholders such as `N/A` into missing values\n"
            "- Remove duplicate rows and rows without a label; mark impossible values (e.g. negative age) as missing\n"
            "- Draw a stratified sample (seed 42) and split it 80% training / 20% testing\n"
            "- Using the training part only, drop identifiers, mostly-empty or constant columns, and fields that "
            "would reveal the answer\n\n"
            "Filling gaps, capping outliers, scaling and one-hot encoding are learned later from the training "
            "data only, inside the model."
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
    require(ss.prepared is not None, "Click **Run cleaning and preparation** to continue.")
    p = ss.prepared
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw rows", f"{p.counts['raw_rows']:,}")
    c2.metric("Valid after cleaning", f"{p.counts['valid_rows_after_cleaning']:,}",
              delta=f"{p.counts['valid_rows_after_cleaning'] - p.counts['raw_rows']:,}", delta_color="off")
    c3.metric("Records used", f"{p.counts['rows_used']:,}")
    c4.metric("Columns the model may use", f"{p.counts['n_features']} of {p.counts['raw_columns'] - 1}")
    for w in p.warnings:
        st.warning(w)

    decisions = p.feature_decisions
    excluded = decisions[decisions["decision"] == "excluded"]
    st.subheader("Columns left out, and why")
    if excluded.empty:
        st.write("No columns were left out.")
    else:
        st.dataframe(excluded.assign(column=excluded["column"].map(label_for))[["column", "reason"]],
                     hide_index=True, width="stretch")
    if p.engineered:
        st.caption("New columns created: " + "; ".join(f"{label_for(e['created'])} from `{e['source']}`"
                                                       for e in p.engineered))

    left, right = st.columns([2, 3])
    with left:
        st.subheader("Violation types in the sample")
        bal = pd.DataFrame({"before sampling": pd.Series(p.class_counts_before_sampling),
                            "after sampling": pd.Series(p.class_counts_after_sampling)}).fillna(0).astype(int)
        bal["share"] = (bal["after sampling"] / bal["after sampling"].sum()).map("{:.1%}".format)
        st.dataframe(bal.sort_values("after sampling", ascending=False), width="stretch")
    right.image(fig_to_png_bytes(chart_distribution(p.class_counts_after_sampling, "Violation categories in the sample")))

    with st.expander("Full details: cleaning audit, every column, data dictionary, cleaned records"):
        t1, t2, t3, t4 = st.tabs(["Cleaning audit", "All column decisions", "Data dictionary", "Cleaned records"])
        with t1:
            st.dataframe(p.audit.to_frame(), hide_index=True, width="stretch")
        with t2:
            st.dataframe(decisions, hide_index=True, width="stretch")
        with t3:
            st.dataframe(data_dictionary(ds, p), hide_index=True, width="stretch")
        with t4:
            export = cleaned_export(p)
            st.dataframe(mask_identifiers(export.head(20)), hide_index=True, width="stretch")
            st.caption("Cleaned but not filled, scaled or encoded; those steps are fitted inside the model.")
            st.download_button("Download cleaned records (CSV)", export.to_csv(index=False).encode("utf-8"),
                               file_name="02_cleaned_dataset.csv", mime="text/csv")
    next_step("Train model")

# --------------------------------------------------------------------------
# Train model
# --------------------------------------------------------------------------
elif page == "Train model":
    st.title("3. Train model")
    require(ss.prepared is not None, "Run the Preprocessing step first.", "Preprocessing")
    p = ss.prepared
    st.markdown("<div class='tv-lead'>The model learns from the training records, then is tested once on the "
                "records it has never seen.</div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Training records (80%)", f"{p.counts['train_rows']:,}")
    c2.metric("Testing records (20%)", f"{p.counts['test_rows']:,}")
    c3.metric("Columns used", len(p.numeric_features) + len(p.categorical_features))
    with st.expander("Model settings and columns used"):
        left, right = st.columns(2)
        with left:
            settings = {**RF_PARAMS, "test_size": 0.20, "train_size": 0.80, "stratify": "target"}
            st.dataframe(pd.DataFrame({"parameter": list(settings), "value": [str(v) for v in settings.values()]}),
                         hide_index=True, width="stretch")
            st.caption("Baseline for comparison: DummyClassifier(strategy='most_frequent') on the same split. "
                       + p.split_method)
        with right:
            st.markdown(f"**Numbers ({len(p.numeric_features)}):** "
                        + (", ".join(label_for(f) for f in p.numeric_features) or "-"))
            st.markdown(f"**Categories ({len(p.categorical_features)}):** "
                        + (", ".join(label_for(f) for f in p.categorical_features) or "-"))
    if st.button("Train Random Forest and evaluate", type="primary"):
        with st.spinner("Training 300 trees on the training data and testing them..."):
            try:
                result, paths = run_workflow(ss.ds, p.config, OUTPUT_DIR, prepared=p)
                ss.result, ss.paths, ss.result_sig = result, paths, ss.prepared_sig
                ss.train_error = None
            except (DatasetError, ValueError) as exc:
                ss.train_error = f"Training failed: {exc}"
        st.rerun()  # refresh the sidebar progress
    if ss.get("train_error"):
        st.error(ss.train_error)
    if ss.result is not None:
        r = ss.result
        st.success(f"Model trained. Test accuracy {r.metrics['accuracy']:.1%} "
                   f"(always guessing '{r.baseline_metrics['predicted_class']}': "
                   f"{r.baseline_metrics['accuracy']:.1%}).")
        next_step("Evaluation", "See the results →")

# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
elif page == "Evaluation":
    st.title("4. Evaluation")
    require(ss.result is not None, "Train the model first.", "Train model")
    r = ss.result
    m, b = r.metrics, r.baseline_metrics
    n_classes = len(r.labels)
    chance = 1 / n_classes if n_classes else 0
    gain = m["accuracy"] - b["accuracy"]

    with st.container(border=True):
        st.markdown("**In plain words**")
        if gain <= 0.02:
            st.markdown(
                f"The model got **{m['accuracy']:.1%}** of the {len(r.predictions):,} test records right. "
                f"Always guessing the most common type ('{b['predicted_class']}') gets **{b['accuracy']:.1%}**, "
                f"and a random guess among {n_classes} types gets about **{chance:.1%}**. "
                "So the model did **not** find a useful pattern: in this dataset, the record details do not "
                "tell the violation types apart."
            )
        else:
            st.markdown(
                f"The model got **{m['accuracy']:.1%}** of the {len(r.predictions):,} test records right, "
                f"**{gain * 100:.1f} percentage points** better than always guessing the most common type "
                f"('{b['predicted_class']}', {b['accuracy']:.1%})."
            )

    cols = st.columns(4)
    for col, (key, name, helptext) in zip(cols, [
            ("accuracy", "Accuracy", "Share of test records classified correctly."),
            ("macro_precision", "Macro precision", "When the model names a type, how often it is right (averaged over types)."),
            ("macro_recall", "Macro recall", "How many records of each type the model finds (averaged over types)."),
            ("macro_f1", "Macro F1", "Balance of precision and recall, every type counted equally.")]):
        col.metric(name, f"{m[key]:.3f}", delta=f"{m[key] - b[key]:+.3f} vs baseline", help=helptext)
    st.caption(f"Baseline = always predicting '{b['predicted_class']}' (the most frequent training class). "
               f"Chance level for {n_classes} types ≈ {chance:.3f}.")
    for w in r.warnings:
        st.warning(w)

    t1, t2, t3, t4 = st.tabs(["📊 Charts", "🔀 Confusion matrix", "📋 Per-type results", "🧾 Test predictions"])
    with t1:
        left, right = st.columns(2)
        left.image(str(ss.paths["metrics_png"]))
        right.image(str(ss.paths["dist_png"]))
    with t2:
        st.caption("Rows = actual type, columns = predicted type. Correct answers sit on the diagonal.")
        left, right = st.columns([3, 2])
        left.image(str(ss.paths["cm_png"]))
        with right:
            st.markdown("**Most common mix-ups**")
            mis = r.misclassifications
            if mis.empty:
                st.write("No misclassifications in the test set.")
            else:
                st.dataframe(mis.head(10), hide_index=True, width="stretch")
        with st.expander("Confusion matrix counts as a table"):
            st.dataframe(r.confusion, width="stretch")
    with t3:
        st.dataframe(r.per_class.round(4), hide_index=True, width="stretch")
        if not r.outlier_counts.empty:
            with st.expander("IQR outlier capping (bounds learned from training data)"):
                st.dataframe(r.outlier_counts, hide_index=True, width="stretch")
    with t4:
        st.dataframe(r.predictions, hide_index=True, width="stretch")
    c1, c2 = st.columns([1, 4])
    with c1:
        next_step("Classify record", "Try a record →")
    with c2:
        st.button("Download reports", on_click=go_to, args=("Reports",), key="to_reports")

# --------------------------------------------------------------------------
# Classify record
# --------------------------------------------------------------------------
elif page == "Classify record":
    st.title("5. Classify a record")
    require(ss.result is not None, "Train the model first.", "Train model")
    r = ss.result
    schema = r.feature_schema
    st.markdown("<div class='tv-lead'>Describe a violation record and the model will name the most likely "
                "violation type.</div>", unsafe_allow_html=True)
    tab_one, tab_many = st.tabs(["One record", "Many records (CSV)"])
    with tab_one:
        st.caption("Fields start at the most common (or middle) value from the training data; change any you like.")
        with st.form("single"):
            values = {}
            numeric = [f for f in schema["features"] if f["type"] == "numeric"]
            categorical = [f for f in schema["features"] if f["type"] != "numeric"]
            st.markdown("**Categories**")
            grid = st.columns(3)
            for i, spec in enumerate(categorical):
                cats = spec["categories"]
                default = cats.index(spec["most_frequent"]) if spec["most_frequent"] in cats else 0
                values[spec["name"]] = grid[i % 3].selectbox(label_for(spec["name"]), cats, index=default)
            st.markdown("**Numbers**")
            grid = st.columns(3)
            for i, spec in enumerate(numeric):
                lo, hi, med = spec["train_min"], spec["train_max"], spec["train_median"]
                values[spec["name"]] = grid[i % 3].number_input(
                    label_for(spec["name"]), value=float(med if med is not None else 0),
                    step=1.0 if spec["integer_valued"] else 0.1,
                    format="%.0f" if spec["integer_valued"] else "%.2f",
                    help=f"Training data range: {lo:g} to {hi:g}")
            submitted = st.form_submit_button("Classify record", type="primary")
        if submitted:
            X, errors, notes = validate_new_records(pd.DataFrame([values]), schema)
            for e in errors:
                st.error(e)
            if not errors:
                out = predict_records(r.model, X)
                with st.container(border=True):
                    st.success(f"Predicted violation category: **{out.iloc[0]['predicted_violation']}**")
                    st.caption(f"{out.iloc[0]['model_vote_share']:.0%} of the 300 trees voted for this type. "
                               "This is not a probability or a certainty, and with this dataset the model is "
                               "about as good as guessing.")
    with tab_many:
        st.caption("Upload a CSV with the same columns as the training data, without the violation type. "
                   "Identifiers and the target are never needed.")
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
                    result_df = pd.concat([mask_identifiers(bds.df.reset_index(drop=True)),
                                           out.reset_index(drop=True)], axis=1)
                    st.dataframe(result_df, hide_index=True, width="stretch")
                    st.download_button("Download predictions (CSV)", result_df.to_csv(index=False).encode("utf-8"),
                                       file_name=f"batch_predictions_{r.run_id}.csv", mime="text/csv")
            except DatasetError as exc:
                st.error(str(exc))

# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------
elif page == "Reports":
    st.title("6. Reports")
    require(ss.result is not None and ss.paths is not None,
            "No results yet: train the model first.", "Train model")
    r, paths = ss.result, ss.paths
    with st.container(border=True):
        st.markdown("**Download everything**")
        st.caption(f"Run `{r.run_id}` · started {r.started_at} · finished {r.finished_at}")
        include_model = st.checkbox("Include the trained model (12_model.joblib) in the ZIP", value=False)
        st.download_button("Download all outputs (ZIP)", make_zip(paths, include_model=include_model),
                           file_name=f"{r.run_id}.zip", mime="application/zip", type="primary")
    with st.expander("Download single files"):
        mimes = {".csv": "text/csv", ".json": "application/json", ".png": "image/png", ".md": "text/markdown",
                 ".joblib": "application/octet-stream"}
        grid = st.columns(2)
        for i, (key, name) in enumerate(OUTPUT_FILES.items()):
            path = paths[key]
            grid[i % 2].download_button(f"⬇ {name}", path.read_bytes(), file_name=name,
                                        mime=mimes.get(path.suffix, "application/octet-stream"), key=f"dl_{key}")
    md = paths["results_md"].read_text(encoding="utf-8")
    st.markdown(md.replace("\n## ", "\n#### ").replace("# Results summary", "### Results summary", 1))
    with st.expander("Run summary (09_run_summary.json)"):
        st.json(json.loads(paths["summary"].read_text(encoding="utf-8")))
