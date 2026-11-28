# DSCI 550 Project 2: Numerai Classic v6

An end-to-end empirical study on **Numerai Classic**, an ongoing machine learning tournament in which participants rank about 7,000 global stocks each week by their expected  performance over the next 60 business days, using anonymized features. The project builds a leakage-safe evaluation pipeline, tests one-at-a-time changes to Numerai's official LightGBM example model, and submits predictions to the live tournament.

**Research questions:** 

- Do changes in feature selection and model design improve out-of-sample?
- Numerai CORR consistently across market periods, and are those improvements visible in live scoring?

---

## Team and responsibilities

| Member | Email | Assigned area |
|---|---|---|
| Sahana Nadig | snadig@usc.edu | **Data Preparation & EDA**: download and preprocess the dataset, analyze feature distributions and drift, prepare training and validation sets |
| Xinchen Geng | gengx@usc.edu | **Baseline & Validation**: implement the baseline LightGBM model, time-based validation, historical CORR scores |
| Zheyu Chen | zheyuc@usc.edu | **Model Improvement**: experiment with feature sets, target columns and model combinations |
| Zexu Gao | zexugao@usc.edu | **Live Submissions & Evaluation**: manage live submissions, track leaderboard scores, compare baseline and improved models |

All members share experiment design, code review, interpretation of results, the final report and the presentation.
Roles above are as assigned in the project proposal.

---

## Key dates

| Milestone | Date |
|---|---|
| Proposal | Oct 30, 2026 |
| Status update | Nov 4, 2026 |
| **Code and presentation due** | **Dec 6, 2026** |
| Final presentation | Dec 7 / Dec 9, 2026 |
| Final report due | Dec 14, 2026 |

---

## Repository layout

```
DSCI550_Project2/
├── README.md
├── requirements.txt
├── code/
│   ├── common.py                 shared settings, CORR metric, train/predict helpers
│   ├── 01_download.py
│   ├── 02_eda.py
│   ├── 03_prepare.py
│   ├── 04_experiments.py
│   ├── 05_holdout.py
│   ├── 05b_seed_check.py
│   ├── 05c_refit_final.py
│   └── 06_submit_live.py
├── data/                         downloaded and processed data (NOT in Git)
├── results/
│   ├── eda/                      EDA figures + summary.json
│   ├── model/                    metrics tables, figures, split manifest
│   │   └── models/               trained LightGBM models (included in Git)
│   └── live/                     live prediction CSVs + submissions_log.csv
└── docs/
    ├── data_guide.md             plain-language description of the data
    └── DSCI550_Numerai_Project2_Proposal.pdf
```

---

## Background

### The data (Numerai Classic v6.0)
- **One row** = one stock (`numerai_ticker`) on one date. Dates are weekly; Numerai calls each week an **era**.
- **Training file:** 4,329,443 rows, 835 weeks, 2003-01-03 to 2018-12-28, 14,254 stocks.
- **Validation file:** 2,639,397 rows with a target, 396 weeks, 2019-01-04 to 2026-07-31
  (data downloaded Nov 2, 2026; later downloads contain more weeks).
- **Features:** anonymized whole numbers 0-4, no missing values. Feature sets: small (100),
  medium (350), all (1,040), plus a text column `feature_country` (47 countries), which is dropped.
- **Target:** stock performance over the next 60 business days relative to other stocks that week,
  in five fixed buckets: 0 (5%), 0.25 (20%), 0.5 (50%), 0.75 (20%), 1 (5%).
- **Live data:** a new `live.parquet` is released Tuesday to Saturday; each submission ranks every stock in it.

### The metric: Numerai CORR
Computed **separately for each week**:
1. Rank the predictions and convert the ranks to a bell-shaped (Gaussian) scale.
2. Raise predictions and the centered target to the power 1.5, keeping the sign
   (gives extra weight to the best and worst stocks).
3. Take the Pearson correlation of the two.

Models are summarized by mean weekly CORR, standard deviation, Sharpe ratio (mean ÷ std),
maximum drawdown of cumulative CORR, and share of positive weeks. Typical good values are small
(about 0.01 to 0.03).

---

## Setup

Requires Python 3.10+ and about 8 GB of free disk space. 16 GB of RAM is recommended.

```bash
git clone https://github.com/snadig-usc/DSCI550_Project2.git
cd DSCI550_Project2

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -c "import lightgbm, numerapi, pandas, pyarrow, scipy, matplotlib; print('all good')"
```

**macOS note:** if LightGBM fails to import with a `libomp` error, run `brew install libomp`.

---

## Running the pipeline

Run every command from the project root (`DSCI550_Project2/`), in order. Each step saves its
outputs to `results/`, so a later step can be rerun without repeating earlier ones.

| Step | Command | What it does | Main outputs | Approx. time |
|---|---|---|---|---|
| 1 | `python code/01_download.py` | Downloads `features.json`, `train.parquet`, `validation.parquet` (about 3.5 GB). Resumes if interrupted. | `data/raw/v6.0/` | 5-10 min |
| 2 | `python code/02_eda.py` | Dataset size, stocks per week, target buckets, countries, feature-target correlation by year, sign flips | Figures 1-3, A1-A2, `results/eda/summary.json`, `docs/data_guide.md` | 3-5 min |
| 3 | `python code/03_prepare.py` | Builds train / tuning / holdout splits with 65-business-day gaps; checks for duplicates and date overlap | `data/processed/*.parquet`, `results/model/split_manifest.json`, Figures 4-5 | 3-6 min |
| 4 | `python code/04_experiments.py` | Trains baseline B0 and experiments E1-E4; scores them on tuning; picks the best | `table2_tuning_metrics.csv`, `best.json`, Figures 6 and 10, saved models | 15-40 min |
| 5 | `python code/05_holdout.py` | **Run once.** Scores the baseline and the best model on the untouched holdout | `table3_holdout_metrics.csv`, `holdout_by_year.csv`, `worst_period.json`, Figures 7-9 | ~5 min |
| 5b | `python code/05b_seed_check.py` | Retrains the baseline and the best model with seeds 7, 19, 43 to measure stability | `seed_check.csv` | 30-60 min |
| 5c | `python code/05c_refit_final.py` | Refits both models on **all** weeks with a known target, for live use only | models `FINAL_B0`, `FINAL_BEST` | 10-20 min |
| 6 | `python code/06_submit_live.py ...` | Downloads the current round's live data, predicts, optionally uploads | `results/live/round<N>_<slot>.csv`, `submissions_log.csv` | ~1 min |

### Expected checkpoints
- Step 3 prints **tuning: 183 dates (2019-04-05 to 2022-09-30)**. The holdout starts 2023-01-06,
  and its end date depends on when the data was downloaded.
- Step 4: the baseline B0 should score a mean tuning CORR of roughly **0.005 to 0.012**. It varies
  with the random seed; see the seed check.

---

## Study design

### Chronological split (no leakage)
Each target looks 60 business days ahead, so a target from late 2018 depends on prices from early
2019. To stop future information leaking into training, a **65-business-day gap** (60 + 5 margin)
separates each period:

| Period | Dates | Weeks | Rows | Used for |
|---|---|---:|---:|---|
| Train | 2003-01-03 to 2018-12-28 | 835 | 4,329,443 | fitting models |
| *gap* | 65 business days | | | |
| Tuning | 2019-04-05 to 2022-09-30 | 183 | 1,211,007 | comparing experiments, choosing the best |
| *gap* | 65 business days | | | |
| Holdout | 2023-01-06 to 2026-07-31 | 187 | 1,261,556 | **one** final comparison |

Rows whose target is not yet known (the most recent weeks) are excluded.

### Models
**B0 (baseline):** Numerai's official v6 example: LightGBM with 300 trees, learning rate 0.05,
max depth 5, 31 leaves and 10% of features per tree. It uses the 100 small-set features, a
200,000-row random sample and the main target.

Each experiment changes **one thing** compared with B0:

| ID | Change |
|---|---|
| E1 | medium feature set (350) instead of small (100) |
| E2 | 1,000,000 training rows instead of 200,000 |
| E3 | ensemble: B0 + a model trained on the 20-day target (`target_jupiter_20`), averaging weekly ranks |
| E4 | E1 + E2 together (run only if both beat B0) |

Model settings are kept at the official values; no hyperparameters are tuned.
**Selection rule:** highest mean tuning CORR. The holdout is used once, after the choice is fixed.

### Comparing models
Models are compared **week by week on the same weeks** (paired difference, t-statistic, share of
weeks won). Neighbouring weeks share about 12 weeks of their target window, so weekly scores are
not independent. As a rough correction, divide the t-statistic by √12 ≈ 3.5.

---

## Results (data downloaded Nov 2, 2026)

**Tuning period (183 weeks)**

| Model | Mean CORR | Sharpe | Max drawdown | Weeks > 0 | Diff vs B0 |
|---|---:|---:|---:|---:|---:|
| B0 baseline | 0.0071 | 0.54 | 0.279 | 71% | - |
| E1 medium features | 0.0163 | 1.02 | 0.067 | 87% | +0.0091 |
| E2 1M rows | 0.0079 | 0.48 | 0.458 | 70% | +0.0007 |
| E3 two-target ensemble | 0.0050 | 0.35 | 0.317 | 58% | -0.0022 |
| **E4 medium + 1M rows** | **0.0249** | **1.47** | **0.073** | **91%** | **+0.0177** |

**Holdout period (187 weeks, evaluated once)**

| Model | Mean CORR | Sharpe | Max drawdown | Weeks > 0 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 baseline | 0.0038 | 0.34 | 0.213 | 60% | 0.0083 | 0.0040 | -0.0008 | 0.0034 |
| **E4 medium + 1M rows** | **0.0177** | **1.33** | **0.039** | **93%** | 0.0231 | 0.0225 | 0.0088 | 0.0154 |

**Seed check (seeds 7, 19, 43):** B0 holdout ranges 0.0038-0.0102; E4 holdout ranges 0.0169-0.0184.
E4's worst seed beats B0's best seed.

**Main findings**
- More features gave the largest single gain. More rows helped only when combined with more features.
- Adding a 20-day-target model hurt the 60-day score.
- The improvement holds in every holdout year. 2025 was the weakest year for both models
  (E4's worst drawdown ran from June to September 2025).
- 32 of the 100 small-set features changed the sign of their correlation with the target after 2018.
- Yearly feature strength did not predict yearly model score (r = -0.24 over 8 years).

---

## Live submissions

### One-time setup on numer.ai
1. Create an account and two models (for example `<name>_baseline` and `<name>_main`).
2. **Account Settings → Automation → Create API Key** with exactly these scopes:
   - **Upload submissions and pickled models**
   - **View user info** (needed to look up model IDs)

   Do not enable staking or delete permissions.
3. Copy the public ID and secret key. **Never commit keys or paste them into code.**

### Each round (Tuesday to Saturday)
Run from the project root:
```bash
export NUMERAI_PUBLIC_ID="..."
export NUMERAI_SECRET_KEY="..."

# check the key and the model names
python -c "from numerapi import NumerAPI; print(list(NumerAPI().get_models()))"

# dry run (no upload)
python code/06_submit_live.py --model FINAL_BEST --slot <name>_main

# upload both
python code/06_submit_live.py --model FINAL_B0   --slot <name>_baseline --upload
python code/06_submit_live.py --model FINAL_BEST --slot <name>_main     --upload
```
- You can upload several times in a round. Only the latest valid submission counts.
- Live scores resolve about 60 business days after submission, so rounds entered in Nov-Dec 2026
  finish scoring around Feb 2027.
- Every run appends a row to `results/live/submissions_log.csv`.

**Status:** round 1409 (Nov 28, 2026), both models accepted with 7,030 predictions each. Scores pending.

---

## Troubleshooting

| Problem | Cause / fix |
|---|---|
| `Insufficient permission for read_user_info` | The API key is missing the **View user info** scope. Revoke it and create a new key. |
| `KeyError: '<slot>'` when uploading | The `--slot` name doesn't match the model name on numer.ai. Use the names printed by the check command. |
| `live.parquet` is about twice its normal size | numerapi resumed onto an old file. `06_submit_live.py` deletes the old file before downloading, so update to the current version of the script. |
| Script can't find `data/raw/v6.0/...` | Run commands from the project root, and check that `code/common.py` sets `ROOT = Path(__file__).resolve().parent.parent`. |
| Out of memory in step 3, 4 or 5c | Close other applications, or lower `n_rows` for E2/E4 in `code/04_experiments.py` (for example to 600,000). |
| `libomp` error on macOS | `brew install libomp` |
| Numbers differ slightly from the tables above | Expected if the data was downloaded later (more holdout weeks) or with a different seed. |

---

## Reproducibility notes
- Fixed random seed (7) for row sampling and LightGBM; seed sensitivity is reported separately.
- Data files and processed splits are excluded from Git (`.gitignore`); rerunning steps 1 and 3 regenerates them. Trained models are included in `results/model/models/`, so step 6 can run without retraining.
- `results/model/split_manifest.json` and `results/eda/summary.json` record the exact dates and row
  counts of each run.

## References
- Numerai Tournament: https://numer.ai/
- Numerai Docs: https://docs.numer.ai/
- Numerai example scripts: https://github.com/numerai/example-scripts
- numerapi: https://numerapi.readthedocs.io/
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017
- López de Prado, *Advances in Financial Machine Learning*, Wiley 2018 (purging and embargo)