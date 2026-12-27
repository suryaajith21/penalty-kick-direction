import argparse, glob
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--src", default="artifacts/m4"); ap.add_argument("--prefix", default="m4v")
ap.add_argument("--epochs", default="8"); ap.add_argument("--name", default="m4v"); ap.add_argument("--target", default="kick_direction")
a = ap.parse_args()
eps = [int(e) for e in a.epochs.split(",")]
parts = []
for k in range(5):
    fs = [f"{a.src}/{a.prefix}_fold{k}_e{e}.parquet" for e in eps]
    fs = [f for f in fs if Path(f).exists()]
    if not fs:
        print(f"fold {k}: missing"); continue
    d = pd.concat([pd.read_parquet(f) for f in fs])
    g = d.groupby(["clip", "split"], as_index=False).agg(fold=("fold", "first"), y=("y", "first"), p0=("p0", "mean"), p1=("p1", "mean"), p2=("p2", "mean"))
    parts.append(g); print(f"fold {k}: {len(fs)} epoch files, public acc {(g[g.split=='public'][['p0','p1','p2']].to_numpy().argmax(1) == g[g.split=='public'].y.map({'left':0,'middle':1,'right':2, 'stands in the middle':1}).to_numpy()).mean():.3f}")
d = pd.concat(parts)
pub = d[d.split == "public"]; prv = d[d.split == "private"].groupby("clip", as_index=False).agg(split=("split", "first"), fold=("fold", "first"), y=("y", "first"), p0=("p0", "mean"), p1=("p1", "mean"), p2=("p2", "mean"))
out = pd.concat([pub, prv], ignore_index=True)[["clip", "split", "fold", "y", "p0", "p1", "p2"]]
out["fold"] = out["fold"].astype(int)
out.to_parquet(f"artifacts/s7/{a.name}_{a.target}.parquet", index=False)
print("wrote", f"artifacts/s7/{a.name}_{a.target}.parquet", out.shape, "public", (out.split == "public").sum(), "private", (out.split == "private").sum())
