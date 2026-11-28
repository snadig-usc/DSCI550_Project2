# Numerai Classic v6: Sahana Nadig's end-to-end solution (DSCI 550 Project 2)

Predicts each stock's 60-business-day relative performance with LightGBM, validated
chronologically with 65-business-day gaps, scored with Numerai CORR week by week.

## Setup
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Run in order (from this folder)
| Step | Command | Output |
|---|---|---|
| 1 | `python 01_download.py` | `data/raw/v6.0/` (about 3.5 GB, not in Git) |
| 2 | `python 02_eda.py` | `results/eda/` figures 1-3, A1-A2, `summary.json`; `docs/data_guide.md` |
| 3 | `python 03_prepare.py` | `data/processed/` splits; figures 4-5; `split_manifest.json` |
| 4 | `python 04_experiments.py` | table 2, figures 6 and 10, saved models, `best.json` |
| 5 | `python 05_holdout.py` | table 3, figures 7-9 (run once, after step 4) |
| 6 | `python 06_submit_live.py --model best --slot <slot> --upload` | live CSV + `submissions_log.csv` |

`common.py` holds the shared settings, the CORR metric, and the train/predict helpers.

## Design
- **Split:** train 2003-2018; tuning 2019-04 to 2022-09; holdout 2023-01 onward. 65 business
  days between periods so 60-day targets never overlap.
- **Baseline B0:** Numerai's official LightGBM example (small features, 200k rows).
- **Experiments:** E1 medium features, E2 1M rows, E3 two-target ensemble, E4 E1+E2. One change each.
- **Selection:** highest mean tuning CORR. Holdout is used once, for the final comparison.
- **Metric:** Numerai CORR per week; mean, std, Sharpe, max drawdown, paired difference vs B0.