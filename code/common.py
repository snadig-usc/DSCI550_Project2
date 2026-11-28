"""Settings and helper functions shared by every script.

Run the scripts in order from this folder:  python 01_download.py, python 02_eda.py, ...
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save charts to files, no pop-up windows
import matplotlib.pyplot as plt
from scipy.stats import norm

# ---------- folders ----------
VERSION = "v6.0"
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / VERSION       # files from Numerai (not committed to Git)
PROCESSED = ROOT / "data" / "processed"     # train / tune / hold splits (not committed)
EDA_DIR = ROOT / "results" / "eda"
MODEL_DIR = ROOT / "results" / "model"
LIVE_DIR = ROOT / "results" / "live"
DOCS_DIR = ROOT / "docs"
for folder in (RAW, PROCESSED, EDA_DIR, MODEL_DIR / "models", LIVE_DIR, DOCS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# ---------- study design ----------
MAIN_TARGET = "target"                       # Numerai's main 60-business-day target
TARGETS = ["target", "target_jupiter_20"]    # main target + its 20-day version (for E3)
GAP = pd.offsets.BDay(65)                    # target looks 60 business days ahead, +5 margin
TUNE_END = pd.Timestamp("2022-09-30")        # tuning = 2019..2022, holdout = 2023..2026
SEED = 7

# Numerai's official example model settings
PARAMS = dict(n_estimators=300, learning_rate=0.05, max_depth=5,
              num_leaves=31, colsample_bytree=0.1, verbosity=-1)

# Chart colors (fixed order: baseline is always blue, best model always orange)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
GRAY = "#9c9c9c"
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "lines.linewidth": 2, "font.size": 10,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False})


def load_metadata():
    with open(RAW / "features.json") as f:
        return json.load(f)


def feature_lists():
    """Small (100) and medium (~350) numeric features; feature_country is text so it is left out."""
    sets = load_metadata()["feature_sets"]
    small = [f for f in sets["small"] if f != "feature_country"]
    medium = [f for f in sets["medium"] if f != "feature_country"]
    return small, medium


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("  saved", path.relative_to(ROOT))


# ---------- scoring ----------
def numerai_corr(pred, target):
    """Numerai CORR for one week: rank predictions, make them bell-shaped,
    stretch the tails (power 1.5), then correlate with the centered target."""
    ranked = (pred.rank(method="average") - 0.5) / pred.count()
    gauss = norm.ppf(ranked)
    p = np.sign(gauss) * np.abs(gauss) ** 1.5
    t = target - target.mean()
    t = np.sign(t) * np.abs(t) ** 1.5
    return np.corrcoef(p, t)[0, 1]


def per_date_corr(df, col="prediction"):
    """One CORR score per week (era)."""
    return df.groupby("date").apply(lambda d: numerai_corr(d[col], d[MAIN_TARGET]),
                                    include_groups=False)


def summarize(scores):
    cum = scores.cumsum()
    return pd.Series({"mean": scores.mean(), "std": scores.std(ddof=0),
                      "sharpe": scores.mean() / scores.std(ddof=0),
                      "max_drawdown": (cum.cummax() - cum).max(),
                      "pct_weeks_positive": (scores > 0).mean(),
                      "n_dates": len(scores)})


def paired(a, b):
    """Week-by-week comparison of model a vs model b on the same dates."""
    d = (a - b).dropna()
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if d.std(ddof=1) > 0 else np.nan
    return pd.Series({"mean_diff": d.mean(), "t_stat": t, "pct_weeks_better": (d > 0).mean()})


def worst_drawdown(scores):
    """Start and end dates of the largest peak-to-trough fall in cumulative CORR."""
    cum = scores.cumsum()
    trough = (cum.cummax() - cum).idxmax()
    peak = cum.loc[:trough].idxmax()
    return peak, trough


# ---------- models ----------
def fit(train, features, target=MAIN_TARGET, n_rows=200_000, seed=SEED):
    import lightgbm as lgb
    rows = train.dropna(subset=[target])
    rows = rows.sample(n=min(n_rows, len(rows)), random_state=seed)
    return lgb.LGBMRegressor(**PARAMS, random_state=seed).fit(rows[features], rows[target])


def predict(members, df):
    """members = [(model, features), ...]. Each model's predictions are ranked within
    each week, then the ranks are averaged (a simple ensemble)."""
    out = []
    for _, week in df.groupby("date"):           # one week at a time keeps memory low
        ranks = [pd.Series(m.predict(week[f]), index=week.index).rank(pct=True)
                 for m, f in members]
        out.append(sum(ranks) / len(ranks))
    return pd.concat(out)


def save_members(name, members, specs):
    """Save each model as a LightGBM text file plus a small JSON describing it."""
    entries = []
    for i, ((model, features), spec) in enumerate(zip(members, specs)):
        path = MODEL_DIR / "models" / f"{name}_{i}.txt"
        model.booster_.save_model(str(path))
        entries.append({**spec, "file": path.name, "features": features})
    (MODEL_DIR / "models" / f"{name}.json").write_text(json.dumps(entries, indent=2))


def load_members(name):
    import lightgbm as lgb
    entries = json.loads((MODEL_DIR / "models" / f"{name}.json").read_text())
    return [(lgb.Booster(model_file=str(MODEL_DIR / "models" / e["file"])), e["features"])
            for e in entries]