# Traffic Violation Behavior Classification Using Historical Records

Mini-capstone for **Fundamentals of Data Mining 1**, National Teachers College.

A local Python system that classifies the **recorded traffic violation category**
of historical records with a Random Forest. It has two interfaces that share one engine:

- a **Streamlit dashboard** (`app.py`), and
- the **command-line program** described in the paper (`traffic_violation_classifier.py`).

> The unit of analysis is a *record*, not a driver. The system does not predict
> anyone's future offences, establish guilt, issue fines or identify dangerous drivers.
> The Kaggle page does not say whether the data is real or synthetic, and the data shows
> strong signs of being randomly generated. On it the model scores at chance level
> (accuracy 11.5% vs a 12.2% baseline); see `DOCUMENTATION_UPDATE.md` for the evidence.

## 1. Setup (Windows PowerShell, VS Code terminal)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks `Activate.ps1`, do **not** change the execution policy. Skip
activation and call the venv's Python directly, e.g.
`.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

Python 3.11 also works (`py -3.11 -m venv .venv`); the pinned versions were
tested on Python 3.12.10.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. Get the dataset

The Kaggle CSV (MIT license) is already included as `data/Indian_Traffic_Violations.csv`
(see `data/README.md` and `data/LICENSE`). A fresh copy can be downloaded from
<https://www.kaggle.com/datasets/khushikyad001/indian-traffic-violation>.
Everything runs offline.

## 3. Run the dashboard

```powershell
python -m streamlit run app.py
```

Run it from the project folder so the theme in `.streamlit/config.toml` loads.
A browser tab opens at <http://localhost:8501>. Follow the sidebar:

| Page | What you do |
|---|---|
| Overview | What the project does, and a **Quick start** button that runs the whole analysis on the included dataset |
| Dataset | Use the included CSV or upload one, inspect it, **confirm the target column**; record count (2,500-4,000) under Advanced settings |
| Preprocessing | Run cleaning; review the audit, feature decisions and data dictionary; download cleaned records |
| Train model | See the fixed Random Forest settings and split; train |
| Evaluation | Metrics, baseline comparison, confusion matrix, per-class report, misclassifications |
| Classify record | Classify one new record from a form, or a CSV of records (without the target) |
| Reports | Download every output file or one ZIP |

Pages stay locked (ðŸ”’ in the sidebar) until their earlier steps are done, and each step ends
with a button to the next one. Changing the dataset, target or
settings clears old results so stale numbers are never shown.

### Online version (Streamlit Community Cloud)

The same dashboard is deployed from this repository's `main` branch with main file
`app.py`; it runs on Python 3.14 there (local testing used 3.12). Online runs are temporary: outputs disappear when the app
restarts, so download the ZIP from the Reports page.

## 4. Run the command-line program

```powershell
python traffic_violation_classifier.py --csv "data/Indian_Traffic_Violations.csv" --target "Violation_Type" --rows 4000
```

These are the verified values for the Kaggle file (`Violation_Type` is the real target column).

| Flag | Meaning |
|---|---|
| `--csv` | Path to the CSV (required) |
| `--target` | Target column, original or normalized name. If omitted and there is exactly one candidate it is used; if several, the program lists them and exits with code 2 |
| `--rows` | Valid records to use, 2,500-4,000 (default 4,000) |
| `--output-dir` | Where run folders are created (default `outputs/`) |
| `--include-post-outcome COLUMN` | Include a reviewed post-outcome field (e.g. a fine). Off by default |

Exit codes: `0` success, `1` data/validation error, `2` bad arguments or ambiguous target.
`python traffic_violation_classifier.py --help` shows the help text.

## 5. Outputs

Each run writes to its own folder, `outputs/run_<date>_<time>_<hash>_<random>/`:

| File | Content |
|---|---|
| `01_dataset_inspection.json` | Raw shape, types, missing counts, source metadata, validation |
| `02_cleaned_dataset.csv` | Cleaned records used (approved features + target + split); not imputed or scaled |
| `03_classification_report.csv` | Per-class precision/recall/F1/support plus accuracy, macro and weighted averages |
| `04_confusion_matrix.csv` | Actual (rows) x predicted (columns) counts |
| `05_confusion_matrix.png` | Heatmap |
| `06_violation_distribution.png` | Class frequencies in the records used |
| `07_model_metrics.png` | Accuracy, macro precision, recall and F1 vs baseline |
| `08_test_predictions.csv` | Source row number, actual, predicted, correct |
| `09_run_summary.json` | Settings, counts, metrics, baseline, warnings, versions, timestamps |
| `10_preprocessing_audit.csv` | Every cleaning step with counts, exclusions and outlier caps |
| `11_data_dictionary.csv` | Every column, its type, role and reason |
| `12_model.joblib` | The fitted pipeline (trusted, produced by this program only) |
| `13_feature_schema.json` | Accepted inputs, categories, ranges and rules |
| `14_results_summary.md` | Findings, interpretation and limitations for this run |

## 6. Tests

```powershell
python -m pytest -q
```

The tests use **artificial, randomly generated fixtures** (`tests/conftest.py`). They
check the code only; their scores are never project results.

## 7. Project layout

```text
app.py                         Streamlit dashboard
traffic_violation_classifier.py  CLI (norm_col, clean_text, guess_target, IQRClipper, main)
src/data.py                    CSV loading, header normalization, inspection, target candidates
src/preprocessing.py           Cleaning, sampling, 80/20 split, feature selection, audit
src/modeling.py                IQRClipper, pipeline, Random Forest, evaluation, inference
src/reporting.py               Charts, output files 01-14, ZIP
src/pipeline.py                One function that runs the whole workflow
tests/                         pytest suite (artificial fixtures only)
data/                          Put the Kaggle CSV here (not committed)
outputs/                       One folder per run (not committed)
DEFENSE_GUIDE.md               Plain-English explanations and panel questions
DOCUMENTATION_UPDATE.md        How the implementation maps to the paper; what changed
```

## 8. Method in one paragraph

Headers are normalized; text is trimmed; placeholder text becomes missing; exact
duplicates and rows without a label are removed; impossible values (for example a
negative age) become missing; then a stratified sample (seed 42) of up to 4,000
valid records is drawn. The data is split 80/20 with stratification. Using the
**training split only**, the program drops columns that are >60% missing, constant,
duplicated, identifier-like, post-outcome or suspected target proxies. A single
sklearn `Pipeline` then fits median imputation -> IQR capping -> `StandardScaler` for
numbers and most-frequent imputation -> `OneHotEncoder(handle_unknown='ignore')` for
categories, followed by `RandomForestClassifier(n_estimators=300, class_weight='balanced',
random_state=42, min_samples_leaf=2, n_jobs=-1)`. The test split is used once, for
the final evaluation, alongside a most-frequent-class baseline.
