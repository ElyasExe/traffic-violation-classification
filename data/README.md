# data/

This folder holds the **original, unedited** Kaggle CSV,
`data/Indian_Traffic_Violations.csv`. It is committed so the online (Streamlit Cloud)
app can use it straight away; it is redistributed under its MIT license (see
`data/LICENSE`). Any other CSV you put here stays local (see `.gitignore`).

## Where to get it (if you need a fresh copy)
1. Open <https://www.kaggle.com/datasets/khushikyad001/indian-traffic-violation>.
2. Sign in to Kaggle and click **Download** (manual download is fine; the
   program never asks for your Kaggle credentials).
3. Unzip and copy the CSV into this folder. Do not open and re-save it in Excel.

## Provenance record

| Item | Value |
|---|---|
| Kaggle title | Indian Traffic Violation ("Indian Traffic Violation Dataset (2023-2024)") |
| Contributor | Khushi Yadav (khushikyad001) |
| License | MIT (as listed in Kaggle metadata, checked 2026-12-07) |
| Kaggle description | "4,000 records of traffic violations reported across different states in India" |
| Collection method | Not described on the Kaggle page |
| Real / synthetic | Not stated by the contributor. The data **looks randomly generated** (near-uniform attributes with no association to the violation type; dates 2023-01-01 to 2033-12-13; records contradict their labels). Disclose this in the paper and defense. |
| File name | `Indian_Traffic_Violations.csv` (from Kaggle `archive.zip`, 879,171 bytes) |
| Retrieval date | 2026-12-07 (Kaggle public download endpoint) |
| SHA-256 | `f1f602bb1107b77750aff380d4d3f5939737205b4e16caaa0465d70f45d1dc22` |
| Original rows x columns | 4,000 x 33; target column `Violation_Type` (9 categories) |

The program reads column names from the file; nothing in the code assumes a particular schema.
