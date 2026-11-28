"""Step 2: exploratory data analysis (report figures 1-3, appendix figures A1-A2).

Answers: how big is the data, how does the set of stocks change, what do the target
and features look like, and does the feature-target relationship change over time?
Writes charts to results/eda/, numbers to results/eda/summary.json and docs/data_guide.md.
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (RAW, EDA_DIR, DOCS_DIR, MAIN_TARGET, COLORS, GRAY,
                    load_metadata, save_fig)

meta = load_metadata()
small_all = meta["feature_sets"]["small"]                 # 100 numeric + feature_country
numeric = [c for c in small_all if c != "feature_country"]
columns = ["numerai_ticker", "date", MAIN_TARGET] + small_all
summary = {"small_columns": len(small_all), "numeric_features": len(numeric),
           "feature_set_sizes": {k: len(v) for k, v in meta["feature_sets"].items()},
           "target_columns": len(meta["targets"])}

# ---------- training file (2003-2018) ----------
train = pd.read_parquet(RAW / "train.parquet", columns=columns)
train["date"] = pd.to_datetime(train["date"])
summary.update({"train_rows": len(train), "train_dates": train["date"].nunique(),
                "train_first_date": str(train["date"].min().date()),
                "train_last_date": str(train["date"].max().date()),
                "train_stocks": train["numerai_ticker"].nunique(),
                "train_missing_target": int(train[MAIN_TARGET].isna().sum())})

per_week = train.groupby("date").size()
summary["train_stocks_per_week_min"] = int(per_week.min())
summary["train_stocks_per_week_max"] = int(per_week.max())

# Appendix A1: target buckets
share = train[MAIN_TARGET].value_counts(normalize=True).sort_index() * 100
summary["target_share_percent"] = {str(k): round(float(v), 1) for k, v in share.items()}
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.bar([str(k) for k in share.index], share.values, color=COLORS[0], width=0.6)
for x, v in enumerate(share.values):
    ax.text(x, v + 1, f"{v:.0f}%", ha="center", fontsize=9)
ax.set(title="Target values (share of training rows)", xlabel="Target value", ylabel="% of rows")
ax.grid(axis="x", visible=False)
save_fig(fig, EDA_DIR / "A1_target_values.png")

# Feature values and missing values
sample = train[numeric].sample(min(100_000, len(train)), random_state=0)
values = pd.Series(sample.to_numpy().ravel()).value_counts(dropna=False).sort_index()
summary["feature_values"] = ["missing" if pd.isna(v) else str(int(v)) for v in values.index]
missing = train[numeric].isna().mean() * 100
summary["features_with_missing"] = int((missing > 0).sum())
summary["max_missing_percent"] = round(float(missing.max()), 2)

# Appendix A2: countries
countries = train["feature_country"].value_counts() / len(train) * 100
summary["countries"] = int(len(countries))
summary["top_countries_percent"] = {k: round(float(v), 1) for k, v in countries.head(5).items()}
fig, ax = plt.subplots(figsize=(8, 3.5))
top = countries.head(15)
ax.bar(top.index, top.values, color=COLORS[0], width=0.6)
ax.set(title="Top 15 countries (share of training rows)", ylabel="% of rows")
ax.grid(axis="x", visible=False)
save_fig(fig, EDA_DIR / "A2_countries.png")

# ---------- validation file (2019 onward) ----------
valid = pd.read_parquet(RAW / "validation.parquet", columns=columns,
                        filters=[("data_type", "==", "validation")])
valid["date"] = pd.to_datetime(valid["date"])
summary.update({"valid_rows": len(valid), "valid_dates": valid["date"].nunique(),
                "valid_first_date": str(valid["date"].min().date()),
                "valid_last_date": str(valid["date"].max().date()),
                "valid_missing_target": int(valid[MAIN_TARGET].isna().sum())})
both = pd.concat([train, valid], ignore_index=True)

# Figure 1: stocks per week, all years
per_week_all = both.groupby("date").size()
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.plot(per_week_all.index, per_week_all.values, color=COLORS[0])
start = valid["date"].min()
ax.axvline(start, color=GRAY, linestyle="--", linewidth=1)
ax.text(start, per_week_all.max(), "  validation file starts", va="top", fontsize=9, color="#555")
ax.axvspan(pd.Timestamp("2008-09-01"), pd.Timestamp("2009-06-30"), color=GRAY, alpha=0.15, lw=0)
ax.text(pd.Timestamp("2008-09-01"), per_week_all.min(), " 2008-09 crisis", fontsize=8, color="#555")
ax.set(title="Figure 1. Number of stocks per week, 2003-2026", ylabel="Stocks")
save_fig(fig, EDA_DIR / "fig01_stocks_per_week.png")

# ---------- signal over time ----------
scored = both.dropna(subset=[MAIN_TARGET])


def weekly_correlations(df):
    """Pearson correlation of every feature with the target, separately for each week."""
    rows = {}
    for date, week in df.groupby("date"):
        y = week[MAIN_TARGET].to_numpy(dtype=float)
        if y.std() == 0:
            continue
        X = week[numeric].to_numpy(dtype=float)
        Xc, yc = X - X.mean(axis=0), y - y.mean()
        with np.errstate(invalid="ignore", divide="ignore"):
            rows[date] = (Xc * yc[:, None]).sum(0) / np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum())
    return pd.DataFrame.from_dict(rows, orient="index", columns=numeric)


corr_week = weekly_correlations(scored)
corr_year = corr_week.groupby(corr_week.index.year).mean()
signal_year = corr_year.abs().mean(axis=1)
summary["signal_by_year"] = {int(k): round(float(v), 5) for k, v in signal_year.items()}

# Figure 2: average signal strength by year
fig, ax = plt.subplots(figsize=(9, 3.2))
bar_colors = [COLORS[0] if y <= 2018 else COLORS[1] for y in signal_year.index]
ax.bar(signal_year.index.astype(str), signal_year.values, color=bar_colors, width=0.7)
ax.set(title="Figure 2. Average feature-target correlation strength by year",
       ylabel="Mean |correlation|")
ax.legend(handles=[Patch(color=COLORS[0], label="training file (2003-2018)"),
                   Patch(color=COLORS[1], label="validation file (2019+)")],
          fontsize=8, loc="upper right")
ax.tick_params(axis="x", rotation=90)
ax.grid(axis="x", visible=False)
save_fig(fig, EDA_DIR / "fig02_signal_by_year.png")

# Figure 3: the 5 strongest training-period features, year by year
early = corr_year[corr_year.index <= 2018].mean()
late = corr_year[corr_year.index >= 2019].mean()
top5 = early.abs().sort_values(ascending=False).head(5).index
fig, ax = plt.subplots(figsize=(9, 3.8))
for i, f in enumerate(top5):
    ax.plot(corr_year.index, corr_year[f], marker="o", markersize=4, color=COLORS[i], label=f)
ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(2018.5, color=GRAY, linestyle="--", linewidth=1)
ax.set(title="Figure 3. Yearly correlation with the target: 5 strongest features in 2003-2018",
       ylabel="Correlation")
ax.legend(fontsize=7, ncol=2)
save_fig(fig, EDA_DIR / "fig03_top_features_over_time.png")

flipped = int(((np.sign(early) != np.sign(late)) & early.notna() & late.notna()).sum())
summary.update({"signal_train_years": round(float(signal_year[signal_year.index <= 2018].mean()), 4),
                "signal_recent_years": round(float(signal_year[signal_year.index >= 2019].mean()), 4),
                "features_sign_flipped": flipped,
                "top5_features": list(top5)})
(EDA_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

# ---------- data guide ----------
s = summary
guide = f"""# Numerai v6 Data Guide

Written by Sahana Nadig. Generated by `02_eda.py`; numbers come from `results/eda/summary.json`.

## What one row is
Each row is one stock (`numerai_ticker`) on one date. Dates are weekly; Numerai calls each week an era.
The training file has {s['train_rows']:,} rows over {s['train_dates']} weeks, from {s['train_first_date']}
to {s['train_last_date']}, covering {s['train_stocks']:,} different stocks.

## Features
We use the small set: {s['small_columns']} columns, which is {s['numeric_features']} anonymized numeric features
plus `feature_country` (dropped, since it is text). The medium set has {s['feature_set_sizes'].get('medium')} columns.
Numeric features take the values {", ".join(s['feature_values'])}. Features with missing values:
{s['features_with_missing']} of {s['numeric_features']}. The data covers {s['countries']} countries; the largest are
{", ".join(f"{k} {v}%" for k, v in s['top_countries_percent'].items())}.

## Target
`target` is performance over the next 60 business days relative to the other stocks that week, in five
fixed buckets: {", ".join(f"{k}: {v}%" for k, v in s['target_share_percent'].items())}.
Models are judged week by week, not on all rows mixed together.

## The set of stocks changes over time
Stocks per week in the training years range from {s['train_stocks_per_week_min']:,} to
{s['train_stocks_per_week_max']:,}, with a drop during the 2008-2009 crisis (Figure 1).

## Recent years
The validation file has {s['valid_rows']:,} rows over {s['valid_dates']} weeks, from {s['valid_first_date']}
to {s['valid_last_date']}. {s['valid_missing_target']:,} rows have no target yet and are left out.
Average feature-target correlation strength was {s['signal_train_years']} in 2003-2018 and
{s['signal_recent_years']} from 2019 on. {s['features_sign_flipped']} of {s['numeric_features']} features
changed the sign of their correlation between the two periods (Figures 2 and 3).

## Splits
See `results/model/split_manifest.json`, written by `03_prepare.py`.
"""
(DOCS_DIR / "data_guide.md").write_text(guide)
print("EDA done:", json.dumps({k: s[k] for k in ['train_rows', 'valid_rows', 'features_sign_flipped']}))