"""Step 3: build the train / tuning / holdout splits (report figures 4 and 5).

train   = training file, 2003-2018
tuning  = validation weeks more than 65 business days after training ends, up to TUNE_END
holdout = validation weeks more than 65 business days after TUNE_END
The gaps stop 60-day targets from overlapping across splits (no leakage).
"""
import json
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import (RAW, PROCESSED, MODEL_DIR, TARGETS, MAIN_TARGET, GAP, TUNE_END,
                    COLORS, GRAY, feature_lists, save_fig)

small, medium = feature_lists()
features = list(dict.fromkeys(medium + small))
columns = ["numerai_ticker", "date"] + TARGETS + features


def load(name, **kw):
    df = pd.read_parquet(RAW / name, columns=columns, **kw)
    df[features] = df[features].astype("int8")       # values 0-4, 1 byte each saves memory
    df["date"] = pd.to_datetime(df["date"])
    return df.dropna(subset=[MAIN_TARGET])           # rows with no target yet cannot be used


train = load("train.parquet")
valid = load("validation.parquet", filters=[("data_type", "==", "validation")])
assert not train.duplicated(["numerai_ticker", "date"]).any(), "duplicate stock-week rows"
assert train["date"].max() < valid["date"].min(), "training and validation dates overlap"

train_end = train["date"].max()
tune_start, hold_start = train_end + GAP, TUNE_END + GAP
tune = valid[(valid.date > tune_start) & (valid.date <= TUNE_END)]
hold = valid[valid.date > hold_start]

manifest = {}
for name, df in [("train", train), ("tune", tune), ("hold", hold)]:
    df.to_parquet(PROCESSED / f"{name}.parquet", index=False)
    manifest[name] = {"rows": len(df), "dates": int(df.date.nunique()),
                      "first": str(df.date.min().date()), "last": str(df.date.max().date())}
    print(f"{name:5s}: {manifest[name]}")
manifest["gap_business_days"] = 65
(MODEL_DIR / "split_manifest.json").write_text(json.dumps(manifest, indent=2))

# Figure 4: pipeline diagram
steps = ["Download\nv6 data", "EDA\n(drift check)", "Split with\n65-day gaps",
         "Train LightGBM\nB0, E1-E4", "Score weekly\nCORR (tuning)", "Pick best;\nholdout once",
         "Live\nsubmission"]
fig, ax = plt.subplots(figsize=(11, 1.8))
ax.set_xlim(0, len(steps)); ax.set_ylim(0, 1); ax.axis("off")
for i, label in enumerate(steps):
    ax.add_patch(FancyBboxPatch((i + 0.08, 0.2), 0.8, 0.6, boxstyle="round,pad=0.02",
                                facecolor="#cce3fd", edgecolor=COLORS[0], linewidth=1.2))
    ax.text(i + 0.48, 0.5, label, ha="center", va="center", fontsize=8.5)
    if i < len(steps) - 1:
        ax.annotate("", xy=(i + 1.08, 0.5), xytext=(i + 0.9, 0.5),
                    arrowprops=dict(arrowstyle="->", color="#555"))
ax.set_title("Figure 4. Project pipeline", loc="left")
save_fig(fig, MODEL_DIR / "fig04_pipeline.png")

# Figure 5: split timeline
fig, ax = plt.subplots(figsize=(10, 1.9))
bars = [("Train (2003-2018)", train.date.min(), train_end, COLORS[0]),
        ("gap", train_end, tune.date.min(), GRAY),
        ("Tuning", tune.date.min(), tune.date.max(), COLORS[2]),
        ("gap", tune.date.max(), hold.date.min(), GRAY),
        ("Holdout", hold.date.min(), hold.date.max(), COLORS[1])]
for label, a, b, c in bars:
    ax.barh(0, (b - a).days, left=a, height=0.5, color=c, alpha=0.35 if label == "gap" else 1)
    if label != "gap":
        ax.text(a + (b - a) / 2, 0, f"{label}\n{a:%Y-%m} to {b:%Y-%m}", ha="center",
                va="center", fontsize=8, color="white" if label.startswith("Train") else "black")
for gap_start in (train_end, tune.date.max()):
    ax.annotate("65-business-day gap", xy=(gap_start + pd.Timedelta(days=45), 0.25),
                xytext=(gap_start - pd.Timedelta(days=900), 0.55), fontsize=7, color="#555",
                arrowprops=dict(arrowstyle="->", color="#555", lw=0.8))
ax.set_ylim(-0.4, 0.75)
ax.set_yticks([]); ax.grid(False)
ax.spines["left"].set_visible(False)
ax.set_title("Figure 5. Chronological split with gaps between periods", loc="left")
save_fig(fig, MODEL_DIR / "fig05_split_timeline.png")