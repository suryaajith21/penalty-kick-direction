import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _common
from pk.camera import camera_table
from pk.crops import make_crops
from pk.data import load_meta
from pk.detect import load_detections
from pk.features import pose_features
from pk.models import oof_gbdt, score_oof, weighted_score
from pk.pose_hq import pose_crops
from pk.roles import track_roles
from pk.video import load_frames_table

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s0", default="artifacts/s0")
    ap.add_argument("--s1", default="artifacts/s1")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--folds", default="artifacts/folds.csv")
    ap.add_argument("--role-dets", default=None, help="role_model_dets.parquet from the fine-tuned 2-class model (optional)")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    t0 = time.time()
    meta, clicks = load_meta()
    frames = load_frames_table(a.s0)
    det = load_detections(a.s1)
    if a.limit:
        keep = frames["clip"].drop_duplicates().head(a.limit)
        frames, det = frames[frames["clip"].isin(keep)], det[det["clip"].isin(keep)]
    print(f"frames {len(frames)} det {len(det)}", flush=True)

    s2 = out / "s2"
    if not (s2 / "roles.parquet").exists():
        cmd = [sys.executable, "scripts/run_s2.py", "--frames", a.s0, "--det", a.s1, "--out", str(s2), "--folds", a.folds, "--step", "dataset"]
        subprocess.run(cmd, check=True)
        subprocess.run(cmd[:-1] + ["assign"], check=True)
    roles = pd.read_parquet(s2 / "roles.parquet")
    print(f"[{time.time()-t0:.0f}s] roles", roles.groupby(["tag", "role"]).size().to_dict(), flush=True)

    if not (s2 / "tracks.parquet").exists():
        tr = track_roles(det, roles)
        tr.to_parquet(s2 / "tracks.parquet", index=False)
    tr = pd.read_parquet(s2 / "tracks.parquet")
    print(f"[{time.time()-t0:.0f}s] tracks: tracked rate", tr.groupby("tag")["tracked"].mean().round(3).to_dict(), flush=True)

    s3 = out / "s3"
    s3.mkdir(exist_ok=True)
    if not (s3 / "camera.parquet").exists():
        ct = camera_table(frames, det, a.s0)
        ct.to_parquet(s3 / "camera.parquet", index=False)
    ct = pd.read_parquet(s3 / "camera.parquet")
    print(f"[{time.time()-t0:.0f}s] camera: median inliers", int(ct[ct.inliers >= 0].inliers.median()), flush=True)

    s4 = out / "s4"
    if not (s4 / "crops.parquet").exists():
        cr = make_crops(tr, frames, a.s0, s4, out=768, canonical=False)
        cr.to_parquet(s4 / "crops.parquet", index=False)
    cr = pd.read_parquet(s4 / "crops.parquet")
    print(f"[{time.time()-t0:.0f}s] crops {len(cr)}", flush=True)

    s5 = out / "s5"
    s5.mkdir(exist_ok=True)
    if not (s5 / "pose_hq.parquet").exists():
        P = pose_crops(cr, s4, tta=True)
        P.to_parquet(s5 / "pose_hq.parquet", index=False)
    P = pd.read_parquet(s5 / "pose_hq.parquet")
    print(f"[{time.time()-t0:.0f}s] poses {len(P)}; feet conf", P[["lbigtoe_c", "rbigtoe_c", "lheel_c", "rheel_c"]].mean().round(2).to_dict(), flush=True)

    s7 = out / "s7"
    s7.mkdir(exist_ok=True)
    F = pose_features(P, tr)
    F.to_parquet(s7 / "features.parquet", index=False)
    feats = [c for c in F.columns if c != "clip"]
    folds = pd.read_csv(a.folds)
    res = {}
    for target in ["kick_direction", "goalkeeper_direction", "goal_outcome"]:
        r = oof_gbdt(F, meta, folds, feats, target, mirror=True, seeds=(0, 1, 2))
        r.to_parquet(s7 / f"oof_{target}.parquet", index=False)
        res[target] = score_oof(r, target)
        print(f"[{time.time()-t0:.0f}s] M1 {target}: {res[target]}", flush=True)
    print("M1 weighted OOF score:", round(weighted_score(res["kick_direction"], res["goalkeeper_direction"], res["goal_outcome"]), 4))

if __name__ == "__main__":
    main()
