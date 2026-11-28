"""Step 6: make live predictions for the current round and (optionally) upload them.

Usage:
  python 06_submit_live.py --model FINAL_BEST --slot my_main_slot             # writes the CSV only
  python 06_submit_live.py --model FINAL_BEST --slot my_main_slot --upload    # writes and uploads
  python 06_submit_live.py --model FINAL_B0 --slot my_baseline_slot --upload

Before uploading, create a model slot and an API key (with upload rights) on numer.ai and set
NUMERAI_PUBLIC_ID and NUMERAI_SECRET_KEY as environment variables. Never put keys in code or Git.
Rounds are open Tuesday to Saturday; check the round window on numer.ai.
"""
import argparse
import os
from datetime import datetime
import pandas as pd
from numerapi import NumerAPI
from common import RAW, LIVE_DIR, VERSION, load_members

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="FINAL_BEST",
                    help="FINAL_BEST or FINAL_B0 (refit in step 5c), or B0, E1, ... from step 4")
parser.add_argument("--slot", required=True, help="model slot name on numer.ai")
parser.add_argument("--upload", action="store_true")
args = parser.parse_args()

name = args.model
members = load_members(name)

if args.upload:
    if not (os.environ.get("NUMERAI_PUBLIC_ID") and os.environ.get("NUMERAI_SECRET_KEY")):
        raise SystemExit("Set NUMERAI_PUBLIC_ID and NUMERAI_SECRET_KEY first (see the top of this file).")
    napi = NumerAPI(os.environ["NUMERAI_PUBLIC_ID"], os.environ["NUMERAI_SECRET_KEY"])
else:
    napi = NumerAPI()
current_round = napi.get_current_round()
(RAW / "live.parquet").unlink(missing_ok=True)      # always start fresh; a leftover file gets appended to
napi.download_dataset(f"{VERSION}/live.parquet", str(RAW / "live.parquet"))   # new file each round
live = pd.read_parquet(RAW / "live.parquet")
if "numerai_ticker" not in live.columns:
    live = live.reset_index()

preds = sum(pd.Series(m.predict(live[f])).rank(pct=True)
            for m, f in members) / len(members)
sub = pd.DataFrame({"numerai_ticker": live["numerai_ticker"].values, "prediction": preds.values})
assert sub["numerai_ticker"].is_unique and sub["prediction"].between(0, 1).all()
path = LIVE_DIR / f"round{current_round}_{args.slot}.csv"
sub.to_csv(path, index=False)
print(f"round {current_round}: {len(sub):,} predictions from {name} -> {path.name}")

status = "not uploaded"
if args.upload:
    model_id = napi.get_models()[args.slot.lower()]
    submission_id = napi.upload_predictions(str(path), model_id=model_id)
    status = f"uploaded ({submission_id})"
    print(status)

# Log for report table 4
log = LIVE_DIR / "submissions_log.csv"
row = pd.DataFrame([{"round": current_round, "slot": args.slot, "model": name,
                     "predictions": len(sub), "time": datetime.now().isoformat(timespec="minutes"),
                     "status": status}])
row.to_csv(log, mode="a", header=not log.exists(), index=False)