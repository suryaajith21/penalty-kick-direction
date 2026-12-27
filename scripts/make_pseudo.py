import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--members", required=True); ap.add_argument("--epochs", default="8,10")
ap.add_argument("--src", default="artifacts/m4"); ap.add_argument("--min", type=float, default=0.6); ap.add_argument("--out", required=True)
a = ap.parse_args()
K = ["left", "middle", "right"]
rows = []
for k in range(5):
    fs = [f"{a.src}/{m}_fold{k}_e{e}.parquet" for m in a.members.split(",") for e in a.epochs.split(",")]
    fs = [f for f in fs if Path(f).exists()]
    d = pd.concat([pd.read_parquet(f) for f in fs]); d = d[d["split"] == "private"]
    g = d.groupby("clip")[["p0", "p1", "p2"]].mean()
    P = g.to_numpy()
    rows.append(pd.DataFrame({"fold": k, "clip": g.index, "label": np.asarray(K)[P.argmax(1)], "conf": P.max(1).round(3)}))
    print(f"fold {k}: {len(fs)} files, {len(g)} private clips")
out = pd.concat(rows, ignore_index=True); out = out[out["conf"] >= a.min]
out.to_csv(a.out, index=False); print("wrote", a.out, len(out), out["label"].value_counts().to_dict())
