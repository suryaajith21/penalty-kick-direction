import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--members", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--target", default="kick_direction"); ap.add_argument("--dir", default="artifacts/s7")
a = ap.parse_args()
ds = [pd.read_parquet(f"{a.dir}/{m}_{a.target}.parquet") for m in a.members.split(",")]
pc = [c for c in ds[0].columns if c.startswith("p") and c[1:].isdigit()]
d = pd.concat(ds).groupby("clip", as_index=False).agg(split=("split", "first"), fold=("fold", "first"), y=("y", "first"), **{c: (c, "mean") for c in pc})
d = d.set_index("clip").loc[ds[0]["clip"]].reset_index()[["clip", "split", "fold", "y", *pc]]
d.to_parquet(f"{a.dir}/{a.name}_{a.target}.parquet", index=False)
print("wrote", f"{a.dir}/{a.name}_{a.target}.parquet", d.shape)
