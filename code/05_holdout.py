"""Step 5: final check on the holdout period (2023-2026), run ONCE after choosing
the best model on tuning (report table 3, figures 7, 8 and 9)."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (PROCESSED, MODEL_DIR, EDA_DIR, COLORS, GRAY, load_members, predict,
                    per_date_corr, summarize, paired, worst_drawdown, save_fig)

best = json.loads((MODEL_DIR / "best.json").read_text())
names = ["B0"] if best["best"] == "B0" else ["B0", best["best"]]
labels = {"B0": "B0 baseline", best["best"]: best["label"]}

hold = pd.read_parquet(PROCESSED / "hold.parquet")
scores = {}
for n in names:
    hold["prediction"] = predict(load_members(n), hold)
    scores[n] = per_date_corr(hold)

# Table 3
table = pd.DataFrame({labels[n]: summarize(s) for n, s in scores.items()}).T
if len(names) == 2:
    table = table.join(pd.DataFrame({labels[names[1]]: paired(scores[names[1]], scores["B0"])}).T)
table.round(5).to_csv(MODEL_DIR / "table3_holdout_metrics.csv")
pd.DataFrame(scores).to_csv(MODEL_DIR / "holdout_per_date.csv", index_label="date")
by_year = pd.DataFrame({labels[n]: s.groupby(s.index.year).mean() for n, s in scores.items()})
by_year.round(5).to_csv(MODEL_DIR / "holdout_by_year.csv", index_label="year")
print(table.round(4).to_string()); print(by_year.round(4).to_string())

# Figure 7: CORR by year
fig, ax = plt.subplots(figsize=(8, 3.5))
width = 0.8 / len(names)
x = np.arange(len(by_year))
for i, col in enumerate(by_year.columns):
    ax.bar(x + i * width - 0.4 + width / 2, by_year[col], width=width * 0.9,
           color=COLORS[i], label=col)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(x, by_year.index.astype(str))
ax.set(title="Figure 7. Mean weekly CORR by year, holdout period", ylabel="Mean CORR")
ax.legend(fontsize=8); ax.grid(axis="x", visible=False)
save_fig(fig, MODEL_DIR / "fig07_holdout_by_year.png")

# Figure 8: rolling 52-week CORR with the worst drawdown shaded
main = names[-1]
peak, trough = worst_drawdown(scores[main])
fig, ax = plt.subplots(figsize=(9, 3.5))
for i, n in enumerate(names):
    roll = scores[n].rolling(52, min_periods=26).mean()
    ax.plot(roll.index, roll, color=COLORS[i], label=labels[n])
ax.axvspan(peak, trough, color=GRAY, alpha=0.2, lw=0)
ax.text(peak, ax.get_ylim()[1], f" worst drawdown\n {peak:%Y-%m} to {trough:%Y-%m}",
        va="top", fontsize=8, color="#555")
ax.axhline(0, color="black", linewidth=0.8)
ax.set(title="Figure 8. Rolling 52-week mean CORR, holdout period", ylabel="Mean CORR (52 weeks)")
ax.legend(fontsize=8, loc="lower left")
save_fig(fig, MODEL_DIR / "fig08_rolling_corr.png")
(MODEL_DIR / "worst_period.json").write_text(json.dumps(
    {"model": labels[main], "peak": str(peak.date()), "trough": str(trough.date())}))

# Figure 9: does weaker feature signal mean weaker model scores? (links EDA to modeling)
signal = pd.Series(json.loads((EDA_DIR / "summary.json").read_text())["signal_by_year"])
signal.index = signal.index.astype(int)
tuning = pd.read_csv(MODEL_DIR / "tuning_per_date.csv", index_col="date", parse_dates=True)[main]
model_year = pd.concat([tuning, scores[main]]).groupby(lambda d: d.year).mean()
both = pd.DataFrame({"signal": signal, "corr": model_year}).dropna()
r = both["signal"].corr(both["corr"])
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.scatter(both["signal"], both["corr"], s=60, color=COLORS[1] if main != "B0" else COLORS[0],
           edgecolor="white", linewidth=1.5, zorder=3)
for year, row in both.iterrows():
    ax.annotate(str(year), (row["signal"], row["corr"]), xytext=(5, 3),
                textcoords="offset points", fontsize=8)
slope, intercept = np.polyfit(both["signal"], both["corr"], 1)
xs = np.linspace(both["signal"].min(), both["signal"].max(), 10)
ax.plot(xs, slope * xs + intercept, color=GRAY, linestyle="--", linewidth=1)
ax.axhline(0, color="black", linewidth=0.8)
ax.set(title=f"Figure 9. Feature signal vs model score by year (r = {r:.2f})",
       xlabel="Mean |feature-target correlation| (EDA)", ylabel=f"Mean CORR, {labels[main]}")
save_fig(fig, MODEL_DIR / "fig09_signal_vs_score.png")
print(f"signal vs score correlation across {len(both)} years: r = {r:.2f}")