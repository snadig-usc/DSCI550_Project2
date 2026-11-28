"""Step 4: baseline and experiments, scored on the tuning period only
(report table 2, figures 6 and 10).

Each experiment changes ONE thing compared with the baseline B0:
  B0  official example model: small features, 200k training rows, main target
  E1  medium features (~350) instead of small
  E2  1,000,000 training rows instead of 200k
  E3  ensemble: B0 + a second model trained on the 20-day target
  E4  E1 + E2 together (only run if both E1 and E2 beat B0)
The best experiment is the one with the highest mean tuning CORR.
"""
import json
import pandas as pd
import matplotlib.pyplot as plt
from common import (PROCESSED, MODEL_DIR, COLORS, feature_lists, fit, predict,
                    per_date_corr, summarize, paired, save_members, save_fig)

small, medium = feature_lists()
train = pd.read_parquet(PROCESSED / "train.parquet")
tune = pd.read_parquet(PROCESSED / "tune.parquet")

plan = {
    "B0": [dict(features="small", target="target", n_rows=200_000)],
    "E1": [dict(features="medium", target="target", n_rows=200_000)],
    "E2": [dict(features="small", target="target", n_rows=1_000_000)],
    "E3": [dict(features="small", target="target", n_rows=200_000),
           dict(features="small", target="target_jupiter_20", n_rows=200_000)],
}
LABELS = {"B0": "B0 baseline", "E1": "E1 medium features", "E2": "E2 1M rows",
          "E3": "E3 two-target ensemble", "E4": "E4 medium + 1M rows"}
feature_sets = {"small": small, "medium": medium}

scores, importances = {}, {}


def run(name, specs):
    print(f"training {name} ...")
    members = [(fit(train, feature_sets[s["features"]], s["target"], s["n_rows"]),
                feature_sets[s["features"]]) for s in specs]
    save_members(name, members, specs)
    tune["prediction"] = predict(members, tune)
    scores[name] = per_date_corr(tune)
    model, feats = members[0]
    importances[name] = pd.Series(model.feature_importances_, index=feats)
    print(f"  {name}: mean CORR {scores[name].mean():.4f}")


for name, specs in plan.items():
    run(name, specs)
if scores["E1"].mean() > scores["B0"].mean() and scores["E2"].mean() > scores["B0"].mean():
    plan["E4"] = [dict(features="medium", target="target", n_rows=1_000_000)]
    run("E4", plan["E4"])

# Table 2
table = pd.DataFrame({n: summarize(s) for n, s in scores.items()}).T
table = table.join(pd.DataFrame({n: paired(s, scores["B0"]) for n, s in scores.items()}).T)
table.insert(0, "experiment", [LABELS[n] for n in table.index])
table.round(5).to_csv(MODEL_DIR / "table2_tuning_metrics.csv", index_label="id")
pd.DataFrame(scores).to_csv(MODEL_DIR / "tuning_per_date.csv", index_label="date")
print(table.round(4).to_string())

best = max((n for n in scores if n != "B0"), key=lambda n: scores[n].mean())
if scores[best].mean() <= scores["B0"].mean():
    best = "B0"                                       # nothing beat the baseline
(MODEL_DIR / "best.json").write_text(json.dumps({"best": best, "label": LABELS[best],
                                                  "plan": plan[best]}, indent=2))
print("best on tuning:", best)

# Figure 6: cumulative CORR on tuning
fig, ax = plt.subplots(figsize=(9, 3.8))
for i, (n, s) in enumerate(scores.items()):
    ax.plot(s.index, s.cumsum(), color=COLORS[i], label=LABELS[n],
            linewidth=2.6 if n in ("B0", best) else 1.6)
ax.set(title="Figure 6. Cumulative CORR on the tuning period (2019-2022)",
       ylabel="Cumulative CORR")
ax.legend(fontsize=8, loc="upper left")
save_fig(fig, MODEL_DIR / "fig06_tuning_cumulative_corr.png")

# Figure 10: top 20 feature importances of the best model
imp = importances[best]
imp = (imp / imp.sum() * 100).sort_values().tail(20)
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.barh(imp.index, imp.values, color=COLORS[1] if best != "B0" else COLORS[0], height=0.65)
ax.set(title=f"Figure 10. Top 20 features ({LABELS[best]})", xlabel="% of tree splits")
ax.tick_params(axis="y", labelsize=7)
ax.grid(axis="y", visible=False)
save_fig(fig, MODEL_DIR / "fig10_feature_importance.png")