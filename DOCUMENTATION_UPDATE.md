# Documentation update: implementation vs. the paper

How the built system maps to *Final Project Documentation* ("Traffic Violation Behavior
Classification Using Historical Records"). The original document was **not** modified.
All numbers below come from the real run `outputs/run_20261208_101417_7fca4d` on the Kaggle CSV.
Screenshots still have to be captured by the group (list at the end).

> **Status (2026-12-08):** complete. Real run done with
> `python traffic_violation_classifier.py --csv "data/Indian_Traffic_Violations.csv" --target "Violation_Type" --rows 4000`
> (exit code 0). Test suite: 42 passed. The same result was reproduced through the dashboard.

## Real-run results (use these in Chapters 4-6)

**Dataset.** `Indian_Traffic_Violations.csv`, 879,171 bytes, SHA-256
`f1f602bb1107b77750aff380d4d3f5939737205b4e16caaa0465d70f45d1dc22`, downloaded 2026-12-07.
4,000 rows x 33 columns. Target column: **`Violation_Type`**, 9 categories: Drunk Driving 488,
No Helmet 463, Wrong Parking 454, Driving Without License 451, Over-speeding 448, Signal Jumping 446,
No Seatbelt 440, Using Mobile Phone 411, Overloading 399 (nearly balanced; largest/smallest = 1.22).

**Cleaning.** 0 exact duplicates (before and after normalization); 0 missing labels; 0 impossible
values under the noise rules; "N/A" placeholders converted to missing in `Helmet_Worn` (1,349) and
`Seatbelt_Worn` (1,292), both under the 60% limit so they were kept and imputed in the pipeline;
996 blank `Comments`. Valid records: **4,000**; used: **4,000**; training **3,200** / testing **800**
(stratified, seed 42; no repeated predictor rows, so the standard split was used).

**Columns.** 24 predictors: 10 numeric (`Vehicle_Model_Year`, `Driver_Age`, `Number_of_Passengers`,
`Speed_Limit`, `Recorded_Speed`, `Alcohol_Level`, `Previous_Violations`, plus engineered
`date_month`, `date_dayofweek`, `time_hour`) and 14 categorical (`Location`, `Vehicle_Type`,
`Vehicle_Color`, `Registration_State`, `Driver_Gender`, `License_Type`, `Weather_Condition`,
`Road_Condition`, `Issuing_Agency`, `License_Validity`, `Helmet_Worn`, `Seatbelt_Worn`,
`Traffic_Light_Status`, `Breathalyzer_Result`). Excluded: identifiers `Violation_ID`, `Officer_ID`;
post-outcome fields `Fine_Amount`, `Penalty_Points`, `Towed`, `Fine_Paid`, `Payment_Method`,
`Court_Appearance_Required`, `Comments` (values like "Fine Paid On Spot"). No IQR capping was needed
(0 values outside the training bounds in either split).

**Model evaluation (800 test records).**

| Metric | Random Forest | Baseline (always "Drunk Driving") |
|---|---|---|
| Accuracy | 0.1150 | 0.1225 |
| Macro precision | 0.1161 | 0.0136 |
| Macro recall | 0.1148 | 0.1111 |
| Macro F1 | 0.1151 | 0.0243 |

Per-class F1 ranges from 0.078 (Signal Jumping, Overloading, Drunk Driving) to 0.165 (No Seatbelt).
The confusion matrix has no visible diagonal; the largest confusions are Signal Jumping -> Drunk
Driving (16), then five pairs with 15 each. Chance level for 9 classes is 0.111.

**Interpretation (state this plainly).** The model performs at chance level. This is a property of the
data, not a coding error, and three independent checks support it:
1. Association tests on the training split: only 1 of 24 predictors had p < 0.05 (vehicle colour,
   p = 0.013); about 1.2 would be expected by chance alone (chi-square for categorical, Kruskal-Wallis
   for numeric).
2. 5-fold cross-validation inside the training split gave 10.6% ± 0.9% accuracy, matching the test result.
3. The records contradict their own labels: "No Helmet" rows have helmet worn = Yes as often as No,
   "Drunk Driving" rows are breathalyzer-negative as often as positive, and average recorded speed is
   about 70 km/h for every category, including Over-speeding.

The dates also run one record per day from 2023-01-01 to 2033-12-13, contradicting the "2023-2024"
subtitle. Together these strongly suggest the dataset was randomly generated, with each column
filled independently. The Random Forest pipeline is working correctly (it was verified on artificial
data with a real signal, where it clearly beats the baseline); there is simply no pattern for it to learn here.

**Suggested conclusion.** The system successfully implements the full data mining workflow (inspection,
cleaning, leakage-safe preprocessing, Random Forest classification and held-out evaluation). On the
Kaggle "Indian Traffic Violation" dataset, the available attributes do not distinguish violation
categories, so classification accuracy (11.5%) does not exceed the majority-class baseline (12.2%).

**Suggested recommendations.** Use a dataset with documented, real-world provenance (e.g. an official
open-data portal) where attributes are recorded independently of the label; check feature-label
association before modelling; keep the leakage safeguards; and compare additional models with
cross-validation inside the training set only.

## Differences from the paper (state these explicitly)

| Topic | Paper | Implementation | Why |
|---|---|---|---|
| Interface | CLI; Streamlit suggested as future work | CLI **and** Streamlit dashboard sharing one engine | Proposed enhancement; CLI kept as described |
| Minimum records | 2,400-4,000 | **2,500**-4,000 | Stricter reading of the classroom requirement (pending instructor confirmation) |
| Order of duplicate removal | `sampled.drop_duplicates()` (after sampling) | Duplicates removed **before** sampling, and again after text normalization | Prevents duplicates from being sampled and counted twice |
| Sampling | Not detailed | Stratified sample with seed 42, **after** cleaning | Keeps class proportions; reproducible |
| Feature selection | Column rules on the dataset | Statistical column rules learned on the **training split only** | Avoids leakage from the test set |
| Leakage checks | Identifiers and target-revealing columns removed | Adds post-outcome name check (fines, payment, towing, court) and a target-proxy test (one column alone matching the label for >= 95% of training records) | Makes the leakage review auditable |
| Noise | Not specified | Field rules: age 10-100, vehicle year 1950-next year, hour 0-23, speed 0-300, counts/amounts >= 0; invalid values set to missing | Documented, defensible rules; no invented replacements |
| Placeholders | Not specified | "", NA, N/A, null, nan, -, --, ?, #N/A, nil -> missing ("unknown" and "none" kept as categories) | Logged in the audit |
| Category spellings | Text standardization | Case-only variants merged into the most common spelling, logged | Preserves genuinely distinct classes |
| Date/time features | "Only report if implemented" | If a date column parses (>= 90%): month and day of week; time column: hour | Implemented only when present; the raw date is dropped |
| Repeated feature rows | Not discussed | If identical predictor rows exist, a group-aware stratified split keeps them in one partition | Keeps the test set independent; disclosed as a deviation |
| Baseline | Not included | `DummyClassifier(strategy='most_frequent')` on the same split | Shows whether the model learned anything |
| Outputs | `02_cleaned_dataset.csv`, outputs folder | 14 named files in a per-run folder (see README) | Prevents stale results being mixed with new runs |
| Library list | pandas, numpy, matplotlib, scikit-learn | + streamlit, joblib, pytest (pinned in requirements.txt) | UI, model saving, tests |

Unchanged: the title, Random Forest settings (`n_estimators=300, class_weight='balanced',
random_state=42, min_samples_leaf=2, n_jobs=-1`), 80/20 stratified split with
`random_state=42`, median / most-frequent imputation, >60% missing rule, IQR capping with
bounds from training data, `OneHotEncoder(handle_unknown='ignore')`, `StandardScaler`, and
the four metrics (accuracy, macro precision, macro recall, macro F1 with `zero_division=0`).

## Section-by-section notes

**Background / Statement of the problem / Objectives.** No change needed. Objective 4 can now
cite a working dashboard as well as the CLI.

**Scope and limitations.** Change "2,400" to "2,500" (or keep 2,400 if the instructor confirms
the paper's number; `MIN_VALID_ROWS` in `src/data.py` is the single place to change). Add:
"The Kaggle page does not state whether the records are real or synthetic, nor how they were
collected; the data shows strong signs of being randomly generated (see Results)." Keep the existing statements that findings do not generalize and do not establish
guilt or predict individuals.

**Dataset description.** Fill the table from `data/README.md` and the Dataset page: file name,
SHA-256, retrieval date, raw rows x columns 4,000 x 33, target column `Violation_Type`.
Contributor: Khushi Yadav; license: MIT; Kaggle describes 4,000 records (2023-2024).
Real values: see "Real-run results" above.

**Data dictionary.** Paste `11_data_dictionary.csv` from the run folder. The "meaning" column is inferred
from headers; correct it using the Kaggle column descriptions.

**Data inspection.** Screenshots of the Dataset page replace the `df.head()`, `df.shape`,
`df.info()`, `df.describe(include='all')` and `df.isnull().sum()` placeholders.

**Data preprocessing.** The paper's sections A-F match the code. Add the noise rules, placeholder
list, post-outcome/proxy checks and sampling order above. Before/after counts come from
`10_preprocessing_audit.csv` (summarized above). Explain that `02_cleaned_dataset.csv` is cleaned but not
imputed/scaled/encoded; those steps are inside the fitted pipeline.

**Data mining methodology.** Unchanged. Workflow: Dataset -> Inspection -> Preprocessing ->
Train/test split -> Random Forest training (fitted on training data only) -> Classification of
the test set -> Evaluation (with baseline) -> Results -> Interpretation.

**Python implementation.** Program structure now spans `traffic_violation_classifier.py` (CLI;
exposes `norm_col`, `clean_text`, `guess_target`, `IQRClipper`, `main`) and `src/` modules. The
code excerpts in the paper still match the logic. Update "Program Execution" with the README
commands (venv, `pip install -r requirements.txt`, `python -m streamlit run app.py`).

**Results and discussion / Model evaluation.** Use the real-run results above and `03_classification_report.csv`,
`05_confusion_matrix.png`, `06_violation_distribution.png`, `07_model_metrics.png`, and the
interpretation in `14_results_summary.md` (most/least frequent class, best/worst class,
top confusions, comparison with baseline, warnings).

**Conclusion and recommendations.** See the suggested conclusion and recommendations above.

## Screenshots to capture (from the real dataset only)

1. Overview page  2. Dataset page (first rows, missing counts)  3. Preprocessing before/after
metrics  4. Preprocessing audit and feature decisions  5. Train model settings and split
6. Evaluation metrics  7. Confusion matrix  8. Classify record result  9. `outputs/run_...`
folder in Explorer  10. Successful CLI run in the VS Code terminal.

## Presentation outline (8-10 slides)

1. **Title**: project title, group, course, NTC.
2. **Problem**: manual analysis of violation records is slow; data quality issues.
3. **Objectives**: inspect, clean, classify with Random Forest, evaluate, visualize.
4. **Dataset**: Kaggle source, license, size, target, provenance disclosure (real/synthetic unknown).
5. **Workflow**: the pipeline diagram (upload -> clean -> split -> train -> evaluate -> export).
6. **Cleaning**: 4,000 -> 4,000 valid records, 2,641 "N/A" placeholders, 9 excluded columns with reasons.
7. **Model**: Random Forest settings, preprocessing pipeline, leakage safeguards, baseline.
8. **Results**: accuracy 11.5% vs baseline 12.2%, macro F1 0.115 (chance 0.111); confusion matrix; the three checks showing the data has no signal.
9. **Demo**: classify a record live in the dashboard.
10. **Limitations and recommendations**: record-level only, dataset-specific, provenance, next steps.
