"""Step 5c: refit the chosen models on ALL weeks that have a target (2003 to the latest
mature week), for live submissions only.

Why: the models from step 4 learned only from 2003-2018. Model choice was made on tuning and
checked once on holdout; now that the choice is fixed, the newest data should also be used
for prediction. Same settings, same sample sizes; only the data window grows.
Saves models FINAL_B0 and FINAL_BEST, used by 06_submit_live.py.
"""
import json
import pandas as pd
from common import PROCESSED, MODEL_DIR, feature_lists, fit, save_members

small, medium = feature_lists()
feature_sets = {"small": small, "medium": medium}
best = json.loads((MODEL_DIR / "best.json").read_text())
plans = {"FINAL_B0": [dict(features="small", target="target", n_rows=200_000)],
         "FINAL_BEST": best["plan"]}

data = pd.concat([pd.read_parquet(PROCESSED / f"{name}.parquet")
                  for name in ("train", "tune", "hold")], ignore_index=True)
print(f"refit data: {len(data):,} rows, {data.date.min().date()} to {data.date.max().date()}")

for name, specs in plans.items():
    members = [(fit(data, feature_sets[s["features"]], s["target"], s["n_rows"]),
                feature_sets[s["features"]]) for s in specs]
    save_members(name, members, specs)
    print("saved", name)