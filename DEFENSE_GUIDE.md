# Defense Guide (plain English)

Use this to explain the system to the panel. The numbers below come from the real run
`outputs/run_20261208_101417_7fca4d` on the Kaggle CSV. Never quote numbers from the test fixtures.

## Key terms

| Term | Plain explanation |
|---|---|
| **Target** | The answer the model learns to give: here, the recorded violation category. |
| **Features** | The clues the model looks at (e.g. vehicle type, weather, age) to guess the category. |
| **Preprocessing** | Cleaning and formatting the data so the computer can learn from it fairly. |
| **Training** | The model studies records whose answers are known (80% of the data). |
| **Testing** | We check the model on records it has never seen (the other 20%). |
| **Random Forest** | Many decision trees (300 here); each one votes, and the most common vote wins. |
| **Confusion matrix** | A table of actual category (rows) vs predicted category (columns). The diagonal is correct; everything else is a mistake, showing which categories get mixed up. |
| **Accuracy** | Fraction of test records classified correctly. |
| **Precision** (for a class) | Of the records the model *called* "No Helmet", how many really were. |
| **Recall** (for a class) | Of the records that really *were* "No Helmet", how many the model found. |
| **F1 score** | One number balancing precision and recall (their harmonic mean). |
| **Macro average** | The plain average over categories, so small categories count as much as big ones. |
| **Baseline** | A "dumb" model that always predicts the most common category. A useful model must beat it. |

## Why we did things this way

- **Fixed seed (42).** Anyone who runs the program on the same file gets the same
  sample, split and model. It makes the results reproducible and checkable.
- **Stratification.** The training and test sets keep the same category proportions as
  the whole sample, so a rare category is not accidentally missing from testing.
- **Split before learning anything.** Imputation values, IQR limits, scaling and one-hot
  categories are learned from the training data only. Otherwise the model would get a
  peek at the test set (leakage) and the score would be too optimistic.
- **Leakage is unfair.** A column like a fine amount that is set *because of* the violation
  type would let the model read the answer instead of learning patterns. The program
  removes identifiers, copies of the target, post-outcome fields and any column that
  alone matches the label for >= 95% of training records.
- **Low accuracy is still a valid result.** If the available attributes do not carry much
  information about the category, an honest model will score near the baseline. Reporting
  that truthfully is better than inflating it. Suspiciously high scores trigger a leakage
  review instead of celebration.
- **The dataset cannot prove future behaviour.** These are past records from one Kaggle
  dataset. The model describes patterns in *this* data; it does not predict whether a
  person will offend.
- **Why scale numbers if Random Forest doesn't need it?** Trees split on thresholds, so
  scaling does not change their result. It is included because the course rubric requires
  scaling and it keeps the pipeline ready for scale-sensitive models.
- **Why `class_weight='balanced'`?** It gives rarer categories more weight during training
  so the model does not simply ignore them.
- **Why 2,500-4,000 records?** It is the stricter of the paper's (2,400) and the classroom's
  (2,500) minimum, with 4,000 as the maximum. We never duplicate or invent records to reach it.

## Likely panel questions and honest answers

**Why use Indian data for a Philippine school project?**
The assignment required a public dataset with enough labelled traffic-violation records.
This Kaggle dataset was available and suitable for practising classification. We do not
claim the findings apply to the Philippines.

**Where does the data come from? Is it real?**
Kaggle, uploaded by Khushi Yadav under an MIT license. The page says it has 4,000 records
"reported across different states in India" but does not describe how they were collected or
say whether they are real. Our inspection suggests it is randomly generated: every column is
spread almost evenly, dates run daily from 2023 to 2033 (not "2023-2024"), and records contradict
their own labels (a "No Helmet" violation with helmet worn = Yes). We disclose this openly.

**How many records did you use?**
All 4,000 records were valid after cleaning and all were used: 3,200 for training and 800 for
testing. That is inside the required 2,500-4,000 range; nothing was padded or duplicated.

**What did cleaning change?**
No duplicates, missing labels or impossible values were found. 2,641 "N/A" text values in
Helmet_Worn and Seatbelt_Worn were converted to real missing values (then filled with the most
frequent value inside the model). Date and Time became month, day of week and hour. Nine columns
were excluded: two identifiers (Violation_ID, Officer_ID) and seven post-outcome fields.

**Did you have target leakage?**
No. Identifiers and post-outcome fields (Fine_Amount, Penalty_Points, Towed, Fine_Paid,
Payment_Method, Court_Appearance_Required, Comments) were excluded because they are recorded
after the violation category is decided. Every remaining column was also tested for whether it
alone matches the label for 95% or more of records; none did. The near-chance score itself is
also evidence that nothing leaks the answer.

**How good is the model?**
Accuracy 11.5% and macro F1 0.115 on 800 unseen records. Always guessing "Drunk Driving"
gives 12.2% accuracy, and random guessing among 9 categories gives about 11.1%. So the model
performs at chance level. That is a finding about the data, not a bug: only 1 of 24 attributes
showed any statistical association with the category (about what chance predicts), and 5-fold
cross-validation inside the training data gave the same 10.6% ± 0.9%. When we tested the same
pipeline on artificial data that does contain a pattern, it clearly beat the baseline.

**Which categories are confused most?**
No pair stands out: the largest is Signal Jumping predicted as Drunk Driving (16 of 89),
followed by five pairs at 15. Mistakes are spread evenly, as expected when there is no signal.

**Is the data imbalanced?**
Barely: Drunk Driving has 488 records and Overloading 399 (ratio 1.22). We still use
stratified splitting, balanced class weights and macro-averaged metrics so no category is ignored.

**Would it generalize?**
Only to records collected the same way as this dataset. It was tested once on a held-out
20%; we did not tune settings on the test set.

**If the score is so low, did the project fail?**
No. The objective was to build and evaluate a correct data mining workflow. It did that, and the
honest evaluation revealed that this dataset carries no usable pattern. Inflating the result by
using the fine amount or other post-outcome fields would have been leakage.

**Why not deep learning or other models?**
The paper specifies Random Forest; it handles mixed numeric/categorical data well and is
explainable at our level. A majority-class baseline is included for comparison.

**What does "model vote share" mean on the classify page?**
The share of the 300 trees that voted for the predicted category. It is not a calibrated
probability or a guarantee.

## 2-minute demo script

1. Overview: state scope and the provenance disclosure.
2. Dataset: upload the CSV, show the first five rows, missing counts, confirm the target.
3. Preprocessing: run it; show before/after counts and two excluded columns with reasons.
4. Train model: show the fixed settings and 80/20 counts; click Train.
5. Evaluation: read accuracy and macro F1 next to the baseline; explain one confusion.
6. Classify record: enter a record and show the prediction.
7. Reports: download the ZIP.
