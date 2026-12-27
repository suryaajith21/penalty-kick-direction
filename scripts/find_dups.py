import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import _common
from pk.data import load_meta

ap = argparse.ArgumentParser()
ap.add_argument("--s0", default="artifacts/s0")
ap.add_argument("--out", default="artifacts/s7/dup_Cmin.npy")
ap.add_argument("--size", default="32x18")
a = ap.parse_args()
W, H = (int(v) for v in a.size.split("x"))
meta, _ = load_meta(); meta = meta.reset_index(drop=True)
frames = pd.read_parquet(Path(a.s0) / "frames.parquet")
tags = [t for t in frames["tag"].unique() if t != "click"]
idx = {c: i for i, c in enumerate(meta["clip"])}
n = len(meta)
T = np.full((len(tags), n, W * H), np.nan, np.float32)
for r in frames[frames["tag"].isin(tags)].itertuples():
    im = cv2.imread(str(Path(a.s0) / r.image), cv2.IMREAD_GRAYSCALE)
    if im is None:
        continue
    v = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v = (v - v.mean()) / (v.std() + 1e-6)
    T[tags.index(r.tag), idx[r.clip]] = v
pub = np.where(meta["split"] == "public")[0]; pri = np.where(meta["split"] == "private")[0]
C = np.full((n, n), -1.0, np.float32)
block = np.full((len(pri), len(pub)), np.inf, np.float32)
for k in range(len(tags)):
    A, B = T[k, pri], T[k, pub]
    corr = np.nan_to_num(A @ B.T / (W * H), nan=np.inf)
    block = np.minimum(block, corr)
block[~np.isfinite(block)] = -1.0
C[np.ix_(pri, pub)] = block; C[np.ix_(pub, pri)] = block.T
np.save(a.out, C)
best = block.max(1)
print(f"private clips with a public duplicate at >= 0.99: {(best >= 0.99).sum()}; next closest {np.sort(best)[-(int((best >= 0.99).sum()) + 1)]:.4f}")
for i in np.argsort(-best)[:12]:
    print(f"  {meta.loc[pri[i], 'clip']} <- {meta.loc[pub[block[i].argmax()], 'clip']}  {best[i]:.4f}")
