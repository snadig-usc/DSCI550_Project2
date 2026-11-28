"""Step 5b (robustness check): how much do scores move when only the random seed changes?

Each model is retrained with 3 different seeds (the seed picks the training-row sample and
LightGBM's random feature choice). Nothing is selected here: B0 vs the best model was already
decided on tuning; this only measures how stable each result is. Output: seed_check.csv.
"""
import json
import pandas as pd
from common import (PROCESSED, MODEL_DIR, feature_lists, fit, predict, per_date_corr)

SEEDS = [7, 19, 43]
small, medium = feature_lists()
feature_sets = {"small": small, "medium": medium}
best = json.loads((MODEL_DIR / "best.json").read_text())
plans = {"B0 baseline": [dict(features="small", target="target", n_rows=200_000)],
         best["label"]: best["plan"]}

train = pd.read_parquet(PROCESSED / "train.parquet")
periods = {"tuning": pd.read_parquet(PROCESSED / "tune.parquet"),
           "holdout": pd.read_parquet(PROCESSED / "hold.parquet")}

rows = []
for label, specs in plans.items():
    for seed in SEEDS:
        members = [(fit(train, feature_sets[s["features"]], s["target"], s["n_rows"], seed=seed),
                    feature_sets[s["features"]]) for s in specs]
        for period, df in periods.items():
            df["prediction"] = predict(members, df)
            rows.append({"model": label, "seed": seed, "period": period,
                         "mean_corr": per_date_corr(df).mean()})
        print(label, "seed", seed, "done")

result = pd.DataFrame(rows)
result.round(5).to_csv(MODEL_DIR / "seed_check.csv", index=False)
print(result.pivot_table(index=["model", "period"], values="mean_corr",
                         aggfunc=["mean", "std", "min", "max"]).round(4).to_string())