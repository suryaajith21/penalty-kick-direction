import argparse
from pathlib import Path

import _common
from pk.data import load_meta, make_folds
from pk.video import run_inventory

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default="artifacts/s0")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split", default=None, help="public or private; default both")
    ap.add_argument("--clips", default=None, help="CSV with a clip column: only inventory these clips")
    ap.add_argument("--folds", type=Path, help="also write the source-grouped split as CSV")
    a = ap.parse_args()
    meta, clicks = load_meta(a.root)
    if a.folds is not None:
        a.folds.parent.mkdir(parents=True, exist_ok=True)
        make_folds(meta).to_csv(a.folds, index=False)
    if a.split:
        meta = meta[meta["split"] == a.split]
    if a.clips:
        import pandas as pd
        meta = meta[meta["clip"].isin(pd.read_csv(a.clips)["clip"])]
    df = run_inventory(meta, clicks, a.out, workers=a.workers, limit=a.limit)
    print(df.groupby("split")["clip"].nunique().to_dict(), "clips;", len(df), "frames")
    print("clip length s: ", df.drop_duplicates("clip")["t_end"].describe().round(2).to_dict())
    print("padded frames by tag:", df[df.padded].groupby("tag").size().to_dict())
    print("vfr suspects:", int(df.drop_duplicates("clip")["vfr_suspect"].sum()))

if __name__ == "__main__":
    main()
