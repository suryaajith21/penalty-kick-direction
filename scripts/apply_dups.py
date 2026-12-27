import argparse
import numpy as np
import pandas as pd

import _common
from pk.data import load_meta
from pk.submit import write_submission

ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--min-corr", type=float, default=0.99)
a = ap.parse_args()
meta, _ = load_meta(); meta = meta.reset_index(drop=True)
C = np.load("artifacts/s7/dup_Cmin.npy")
pub = np.where(meta.split == "public")[0]; pri = np.where(meta.split == "private")[0]
sub = pd.read_csv(a.src).set_index("clip")
n = 0
for i in pri:
    j = pub[C[i, pub].argmax()]
    if C[i, j] >= a.min_corr:
        src = meta.loc[j]
        sub.loc[meta.loc[i, "clip"], ["kick_direction", "goalkeeper_direction", "goal_outcome"]] = [src.kick_direction, src.goalkeeper_direction, src.goal_outcome]
        n += 1
print(f"copied labels for {n} duplicate private clips")
write_submission(sub.reset_index(), a.dst)
