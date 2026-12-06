# /// script
# requires-python = ">=3.12"
# dependencies = ["datasets>=3.0", "pandas>=2.2"]
# ///
"""Download / prepare the public datasets into data/public/.

Usage:
    uv run scripts/fetch_public_data.py hf          # merchant -> category gold labels
    uv run scripts/fetch_public_data.py tabformer   # sample users from IBM TabFormer (manual download first)

What each one is for:
    hf         DoDataThings/us-bank-transaction-categories on Hugging Face.
               Real-looking statement descriptions with a category label.
               -> gold set to measure the categorizer's accuracy.
    tabformer  IBM's synthetic credit card dataset (24M rows). Too big to ship,
               so we sample a few users and write each one as a card export the
               agent has never seen -> "mystery format" test for the schema mapper.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ROOT / "data" / "public"
RAW = PUBLIC / "raw"


def fetch_hf(sample: int = 1000, seed: int = 4570):
    from datasets import load_dataset

    ds = load_dataset("DoDataThings/us-bank-transaction-categories")
    df = pd.concat([split.to_pandas() for split in ds.values()], ignore_index=True)
    print(f"columns: {list(df.columns)}, rows: {len(df):,}")
    print(df["category"].value_counts().to_string())

    PUBLIC.mkdir(parents=True, exist_ok=True)
    df.to_csv(PUBLIC / "hf_bank_categories_full.csv", index=False)
    # A stratified sample is enough for an eval and keeps eval cost down.
    per_cat = max(1, sample // df["category"].nunique())
    small = (df.groupby("category", group_keys=False)
               .apply(lambda g: g.sample(min(len(g), per_cat), random_state=seed)))
    small.to_csv(PUBLIC / "hf_bank_categories_eval.csv", index=False)
    print(f"wrote {len(small)} rows -> data/public/hf_bank_categories_eval.csv")


def fetch_tabformer(n_users: int = 3, months: int = 6, seed: int = 4570):
    """Expects the extracted TabFormer CSV somewhere under data/public/raw/.

    Get it from https://ibm.box.com/v/tabformer-data (or git-lfs in
    github.com/IBM/TabFormer, data/credit_card/), extract the archive, and put
    the .csv in data/public/raw/.
    """
    candidates = sorted(RAW.glob("*.csv")) if RAW.exists() else []
    src = next((p for p in candidates if "User" in pd.read_csv(p, nrows=1).columns), None)
    if src is None:
        sys.exit("No TabFormer CSV found in data/public/raw/. See the docstring for where to get it.")

    print(f"reading {src.name} (this file is large; reading in chunks)")
    users = None
    keep = []
    for chunk in pd.read_csv(src, chunksize=1_000_000):
        if users is None:
            users = sorted(chunk["User"].unique())[:: max(1, len(chunk["User"].unique()) // n_users)][:n_users]
        keep.append(chunk[chunk["User"].isin(users)])
    df = pd.concat(keep, ignore_index=True)

    PUBLIC.mkdir(parents=True, exist_ok=True)
    for u in users:
        d = df[df["User"] == u].copy()
        d["date"] = pd.to_datetime(dict(year=d["Year"], month=d["Month"], day=d["Day"]))
        last = d["date"].max()
        d = d[d["date"] > last - pd.DateOffset(months=months)]
        # Leave the columns as TabFormer has them: that is the point of the test.
        out = PUBLIC / f"tabformer_user{u}.csv"
        d.drop(columns=["date"]).to_csv(out, index=False)
        print(f"wrote {len(d):,} rows -> {out.relative_to(ROOT)}")
    print("Note: TabFormer merchant names are numeric IDs. Use the MCC column for categories.")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "hf"
    {"hf": fetch_hf, "tabformer": fetch_tabformer}[which]()
