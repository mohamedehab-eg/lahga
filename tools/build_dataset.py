"""Rebuild data/train.csv, data/val.csv and data/test.csv from the public source.

Only needed if you want to recreate the CSVs yourself; the repo already
contains them. It needs two extra packages:

    pip install pandas pyarrow
    python tools/build_dataset.py

What it does
------------
1. downloads the public "Arabic Dialectical Tweets" parquet file (MIT licence)
2. keeps the five dialects that have enough tweets
3. removes duplicates and very short texts
4. takes the same number of tweets per dialect, so no dialect dominates
5. splits each dialect 80 / 10 / 10 into train / val / test with a fixed seed

Because the split is per dialect and the seed is fixed, running this script
again gives exactly the same files.
"""

import io
import os
import sys
import urllib.request

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.normalize import tokenize  # noqa: E402

SOURCE_URL = (
    "https://huggingface.co/datasets/amgadhasan/arabic_tweets_dialects"
    "/resolve/main/data/train-00000-of-00001.parquet"
)
DIALECTS = ["EG", "LY", "LB", "SD", "MA"]
PER_DIALECT = 2500
MIN_WORDS = 4
SEED = 42
SPLIT = (0.8, 0.1, 0.1)


def load_source():
    print(f"downloading {SOURCE_URL}")
    with urllib.request.urlopen(SOURCE_URL, timeout=120) as response:
        raw = response.read()
    return pd.read_parquet(io.BytesIO(raw))


def main():
    frame = load_source()
    print(f"source rows: {len(frame)}")
    frame = frame[frame["dialect"].isin(DIALECTS)]
    frame = frame.drop_duplicates(subset=["text"])
    frame = frame[frame["text"].str.len() > 15]
    frame["n_words"] = frame["text"].map(lambda t: len(tokenize(t)))
    frame = frame[frame["n_words"] >= MIN_WORDS]
    print(f"after cleaning: {len(frame)}")

    parts = []
    for dialect in DIALECTS:
        subset = frame[frame["dialect"] == dialect].sample(
            n=min(PER_DIALECT, (frame["dialect"] == dialect).sum()), random_state=SEED
        )
        subset = subset.sample(frac=1.0, random_state=SEED)  # shuffle inside the dialect
        n = len(subset)
        n_train = int(n * SPLIT[0])
        n_val = int(n * SPLIT[1])
        subset = subset.assign(
            split=["train"] * n_train
            + ["val"] * n_val
            + ["test"] * (n - n_train - n_val)
        )
        parts.append(subset[["text", "dialect", "split"]])
        print(f"{dialect}: {n} rows -> {n_train} train / {n_val} val / {n - n_train - n_val} test")

    data = pd.concat(parts).sample(frac=1.0, random_state=SEED)
    data_dir = os.path.join(ROOT, "data")
    os.makedirs(data_dir, exist_ok=True)
    for split in ("train", "val", "test"):
        path = os.path.join(data_dir, f"{split}.csv")
        data[data["split"] == split][["text", "dialect"]].to_csv(
            path, index=False, encoding="utf-8"
        )
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
