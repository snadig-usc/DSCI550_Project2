"""Step 1: download the Numerai v6 files we need (about 3.5 GB in total).
Interrupted downloads resume where they stopped."""
import time
from numerapi import NumerAPI
from common import RAW, VERSION

FILES = ["features.json", "train.parquet", "validation.parquet"]
napi = NumerAPI()

for name in FILES:
    for attempt in range(1, 11):
        try:
            napi.download_dataset(f"{VERSION}/{name}", str(RAW / name))
            print("ok:", name)
            break
        except Exception as error:
            print(f"{name}: attempt {attempt} failed ({type(error).__name__}), retrying in 10 s")
            time.sleep(10)
    else:
        raise RuntimeError(f"Could not download {name}")