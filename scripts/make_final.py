import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _common
from pk.data import GK, KICK, load_meta
from pk.models import score_oof, stack, weighted_score
from pk.submit import write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--kick", default="m1ak,m2k,m2g,m4LtPx3,m4HtP,m4HtPl")
ap.add_argument("--keeper", default="m1,m1c,m2,m2g,m2k,m2kc,m4vg")
ap.add_argument("--tag", default="v34e")
ap.add_argument("--out", default="artifacts")
a = ap.parse_args()
out = Path(a.out); s7 = out / "s7"
meta, _ = load_meta(); meta = meta.reset_index(drop=True)
folds = pd.read_csv(out / "folds.csv")

heads = {}
for target, names, classes in (("kick_direction", a.kick, KICK), ("goalkeeper_direction", a.keeper, GK)):
    members = {n: pd.read_parquet(s7 / f"{n}_{target}.parquet") for n in names.split(",")}
    res, C = stack(members, target, meta, folds)
    rep = score_oof(res, target)
    print(f"{target}: members {names} -> OOF {rep['acc']:.4f} (C={C}, folds {rep['per_fold']})")
    heads[target] = res.set_index("clip")
pri = meta[meta["split"] == "private"]["clip"]
sub = pd.DataFrame({"clip": pri.to_numpy()})
for target, classes in (("kick_direction", KICK), ("goalkeeper_direction", GK)):
    P = heads[target].loc[sub["clip"], [f"p{i}" for i in range(3)]].to_numpy()
    sub[target] = np.asarray(classes)[P.argmax(1)]
sub["goal_outcome"] = "goal"
w = weighted_score(score_oof(heads["kick_direction"].reset_index(), "kick_direction"),
                   score_oof(heads["goalkeeper_direction"].reset_index(), "goalkeeper_direction"), {"acc": 0.0})
print(f"weighted OOF {w:.4f}")
p = write_submission(sub, out / "submissions" / f"stack_{a.tag}.csv")
subprocess.run([sys.executable, str(Path(__file__).with_name("apply_dups.py")), str(p), str(out / "submissions" / f"stack_{a.tag}_dup.csv")], check=True)
print("wrote", out / "submissions" / f"stack_{a.tag}_dup.csv")
