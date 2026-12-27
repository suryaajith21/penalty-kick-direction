import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import _common
from pk.data import load_meta
from pk.detect import load_detections
from pk.roles import (KEEP_FEATS, PICK_FEATS, ball_rule, build_role_dataset, candidate_features, fit_picker_crossfit,
                      keeper_features, matched_clicks, pick_argmax, predict_roles_model, train_role_model, vote_roles)
from pk.video import ANCHOR_TAG, CLICK_TAG, load_frames_table

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=None)
ap.add_argument("--frames", default="artifacts/s0")
ap.add_argument("--det", default="artifacts/s1")
ap.add_argument("--out", default="artifacts/s2")
ap.add_argument("--folds", default="artifacts/folds.csv")
ap.add_argument("--step", default="all")
ap.add_argument("--weights", default="yolo11l-pose.pt")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--device", default=None)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
meta, clicks = load_meta(a.root)
frames = load_frames_table(a.frames)
det = load_detections(a.det)
folds = pd.read_csv(a.folds)
steps = ["dataset", "train", "predict", "assign"] if a.step == "all" else [a.step]

if "dataset" in steps:
    mc = matched_clicks(frames, det, clicks)
    print("clicks matched: kicker", mc.kicker_idx.notna().mean().round(3), "keeper", mc.keeper_idx.notna().mean().round(3),
          "both", mc.both.mean().round(3), "of", len(mc))
    mc.to_parquet(out / "matched_clicks.parquet", index=False)
    build_role_dataset(frames, det, clicks, folds, a.frames, out / "pose_dataset")
if "train" in steps:
    best = train_role_model(out / "pose_dataset" / "kicker_keeper.yaml", a.weights, a.epochs, 1280, a.batch, a.device,
                            project=str(out), name="kk_pose")
    print("best weights:", best)
if "predict" in steps:
    rd = predict_roles_model(out / "kk_pose" / "weights" / "best.pt", frames, a.frames, device=a.device)
    rd.to_parquet(out / "role_model_dets.parquet", index=False)
if "assign" in steps:
    role_det = pd.read_parquet(out / "role_model_dets.parquet") if (out / "role_model_dets.parquet").exists() else None
    mc = pd.read_parquet(out / "matched_clicks.parquet").set_index("clip")
    results = []
    for tag in (CLICK_TAG, ANCHOR_TAG):
        cand = candidate_features(det, frames, tag)
        if len(cand) == 0:
            continue
        lab_k = cand.apply(lambda r: float(mc.loc[r['clip'], "kicker_idx"] == r.det_idx) if (tag == CLICK_TAG and r['clip'] in mc.index and pd.notna(mc.loc[r['clip'], "kicker_idx"])) else np.nan, axis=1)
        if tag == CLICK_TAG:
            pk_ = fit_picker_crossfit(cand, lab_k, folds, PICK_FEATS)
            kick_idx = pick_argmax(cand, pk_)
            cand_g = keeper_features(cand, kick_idx)
            lab_g = cand.apply(lambda r: float(mc.loc[r['clip'], "keeper_idx"] == r.det_idx) if (r['clip'] in mc.index and pd.notna(mc.loc[r['clip'], "keeper_idx"])) else np.nan, axis=1)
            pg_ = fit_picker_crossfit(cand_g, lab_g, folds, KEEP_FEATS)
            keep_idx = pick_argmax(cand_g, pg_)
            hit_k = np.mean([kick_idx.get(c) == mc.loc[c, "kicker_idx"] for c in mc.index if pd.notna(mc.loc[c, "kicker_idx"]) and c in kick_idx])
            hit_g = np.mean([keep_idx.get(c) == mc.loc[c, "keeper_idx"] for c in mc.index if pd.notna(mc.loc[c, "keeper_idx"]) and c in keep_idx])
            print(f"[{tag}] picker OOF hit-rate: kicker {hit_k:.3f} keeper {hit_g:.3f}")
            pickers = (cand, pk_, cand_g, pg_)
        else:
            cand_c, pk_c, cand_gc, pg_c = pickers
            import lightgbm as lgb
            y = cand_c.apply(lambda r: float(mc.loc[r['clip'], "kicker_idx"] == r.det_idx) if (r['clip'] in mc.index and pd.notna(mc.loc[r['clip'], "kicker_idx"])) else np.nan, axis=1).to_numpy()
            ok = np.isfinite(y)
            mk = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0, verbose=-1).fit(cand_c.loc[ok, PICK_FEATS], y[ok])
            pk_ = mk.predict_proba(cand[PICK_FEATS])[:, 1]
            kick_idx = pick_argmax(cand, pk_)
            cand_g = keeper_features(cand, kick_idx)
            yg = cand_gc.apply(lambda r: float(mc.loc[r['clip'], "keeper_idx"] == r.det_idx) if (r['clip'] in mc.index and pd.notna(mc.loc[r['clip'], "keeper_idx"])) else np.nan, axis=1).to_numpy()
            okg = np.isfinite(yg)
            mg = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0, verbose=-1).fit(cand_gc.loc[okg, KEEP_FEATS], yg[okg])
            pg_ = mg.predict_proba(cand_g[KEEP_FEATS])[:, 1]
            keep_idx = pick_argmax(cand_g, pg_)
        b_idx = ball_rule(cand)
        roles = vote_roles(det, cand, kick_idx, keep_idx, b_idx, role_det, tag)
        roles["picker_prob"] = roles.apply(lambda r: float(pk_[cand.det_idx == r.get("det_idx", -1)].max()) if False else np.nan, axis=1)
        results.append(roles)
        print(f"[{tag}] decided by:", roles.groupby(["role", "source"]).size().to_dict())
        print(f"[{tag}] model agreement:", roles.groupby("role")["agree_model"].mean().round(3).to_dict(),
              "ball agreement (kicker):", roles[roles.role == "kicker"]["agree_ball"].mean().round(3))
    pd.concat(results, ignore_index=True).to_parquet(out / "roles.parquet", index=False)
    print("wrote", out / "roles.parquet")
