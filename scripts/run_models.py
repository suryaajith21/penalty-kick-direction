import argparse
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

import _common
from pk.data import load_meta, score
from pk.features import pose_features
from pk.models import oof_gbdt, predictions, score_oof, stack, weighted_score
from pk.submit import write_submission

TARGETS = ["kick_direction", "goalkeeper_direction", "goal_outcome"]

def stage_m1(a, out, s7, meta, folds, t0):
    P = pd.read_parquet(out / "s5" / "pose_hq.parquet")
    tr = pd.read_parquet(out / "s2" / "tracks.parquet")
    cam = pd.read_parquet(out / "s3" / "camera.parquet") if (out / "s3" / "camera.parquet").exists() else None
    ball = None
    det_dir = next((d for d in (out / "colab_s1", out / "s1") if (d / "frames.parquet").exists() or list(d.glob("det_part*.parquet"))), None)
    if (s7 / "ball.parquet").exists():
        ball = pd.read_parquet(s7 / "ball.parquet")
    elif det_dir is not None:
        from pk.detect import balls, load_detections
        from pk.features import ball_table
        ball = ball_table(balls(load_detections(det_dir)), tr); ball.to_parquet(s7 / "ball.parquet", index=False)
    if ball is not None:
        print(f"ball found at {ball.groupby('tag').size().to_dict()}", flush=True)
    F = pose_features(P, tr, camera=cam, ball=ball)
    if a.meta_feats:
        mm = meta.set_index("clip")
        F["pref_foot_L"] = F["clip"].map(mm["preferred_foot"].map({"left": 1.0, "right": -1.0}).to_dict()).astype(float)
        F["gender_F"] = F["clip"].map((mm["gender"] == "F").astype(float).to_dict())
    F.to_parquet(s7 / "features.parquet", index=False)
    feats = [c for c in F.columns if c != "clip"]
    kicker_feats = [c for c in feats if not c.startswith("gk_")]
    print(f"[{time.time()-t0:.0f}s] features {F.shape}", flush=True)
    report = {}
    for t in TARGETS:
        r = oof_gbdt(F, meta, folds, feats, t, mirror=True, seeds=(0, 1, 2), canon=a.canon)
        r.to_parquet(s7 / f"{a.m1_tag}_{t}.parquet", index=False)
        report[f"m1_{t}"] = score_oof(r, t); print(f"[{time.time()-t0:.0f}s] M1 {t}: {report[f'm1_{t}']}", flush=True)
        if t == "kick_direction":
            rk = oof_gbdt(F, meta, folds, kicker_feats, t, mirror=True, seeds=(0, 1, 2), canon=a.canon)
            rk.to_parquet(s7 / f"{a.m1_tag}k_{t}.parquet", index=False)
            report[f"m1k_{t}"] = score_oof(rk, t); print(f"[{time.time()-t0:.0f}s] M1 kicker-only {t}: {report[f'm1k_{t}']}", flush=True)
    print("M1 weighted OOF:", round(weighted_score(report["m1_kick_direction"], report["m1_goalkeeper_direction"], report["m1_goal_outcome"]), 4), flush=True)
    json.dump(report, open(s7 / f"report_{a.m1_tag}.json", "w"), indent=1)

def stage_m2(a, out, s7, meta, folds, t0):
    from pk.seqmodel import oof_transformer
    P = pd.read_parquet(out / "s5" / "pose_hq.parquet")
    tr = pd.read_parquet(out / "s2" / "tracks.parquet")
    res = oof_transformer(P, tr, meta, folds, seeds=tuple(int(x) for x in a.m2_seeds.split(',')), epochs=a.m2_epochs, roles=tuple(a.m2_roles.split(',')), canon=a.m2_canon)
    report = {}
    for t in TARGETS:
        res[t].to_parquet(s7 / f"{a.m2_tag}_{t}.parquet", index=False)
        report[f"m2_{t}"] = score_oof(res[t], t); print(f"[{time.time()-t0:.0f}s] M2 {t}: {report[f'm2_{t}']}", flush=True)
    print("M2 weighted OOF:", round(weighted_score(report["m2_kick_direction"], report["m2_goalkeeper_direction"], report["m2_goal_outcome"]), 4), flush=True)
    json.dump(report, open(s7 / f"report_{a.m2_tag}.json", "w"), indent=1)

def stage_stack(a, out, s7, meta, folds, t0):
    members = {t: {} for t in TARGETS}
    report = {}
    for t in TARGETS:
        for p in sorted(glob.glob(str(s7 / f"m[1-9]*_{t}.parquet"))):
            name = Path(p).stem[: -len(t) - 1]
            if a.members and name not in a.members.split(","):
                continue
            r = pd.read_parquet(p)
            if r["clip"].nunique() != meta["clip"].nunique():
                print(f"skip {name}: {r['clip'].nunique()} clips"); continue
            members[t][name] = r; report[f"{name}_{t}"] = score_oof(r, t)
        accs = {n: report[f"{n}_{t}"]["acc"] for n in members[t]}
        print(f"{t}: members {accs}", flush=True)
    stacked = {}
    for t in TARGETS:
        mem = dict(members[t])
        others = {"goal_outcome": ("kick_direction", "goalkeeper_direction"), "kick_direction": ("goalkeeper_direction",), "goalkeeper_direction": ("kick_direction",)}
        if t == "goal_outcome" or a.cross:
            for u in others[t]:
                for n, r in members[u].items():
                    mem[f"{n}_{u[:4]}"] = r
        r, C = stack(mem, t, meta, folds)
        r.to_parquet(s7 / f"stack_{t}.parquet", index=False); stacked[t] = r
        report[f"stack_{t}"] = {**score_oof(r, t), "C": C}; print(f"[{time.time()-t0:.0f}s] stack {t}: {report[f'stack_{t}']}", flush=True)
    report["stack_weighted"] = round(weighted_score(report["stack_kick_direction"], report["stack_goalkeeper_direction"], report["stack_goal_outcome"]), 4)
    print("STACK weighted OOF:", report["stack_weighted"], flush=True)
    pred = predictions(stacked)
    pub_goal_rate = float((meta[meta["split"] == "public"]["goal_outcome"] == "goal").mean())
    if report["stack_goal_outcome"]["acc"] < pub_goal_rate:
        print(f"goal head {report['stack_goal_outcome']['acc']:.3f} < constant {pub_goal_rate:.3f}: predicting goal everywhere")
        pred["goal_outcome"] = "goal"; report["goal_constant_fallback"] = True
    pub = meta[meta["split"] == "public"]
    print("sanity: public argmax score", {k: round(v, 4) for k, v in score(pub, pred[pred["clip"].isin(pub["clip"])]).items()})
    path = write_submission(pred[pred["clip"].isin(meta[meta["split"] == "private"]["clip"])], out / "submissions" / f"stack_{a.tag}.csv")
    print("wrote", path)
    json.dump(report, open(s7 / f"report_{a.tag}.json", "w"), indent=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--folds", default="artifacts/folds.csv")
    ap.add_argument("--stage", default="all", choices=["all", "m1", "m2", "stack"])
    ap.add_argument("--members", default="", help="stack: comma list of member names to use (default: all present)")
    ap.add_argument("--m2-epochs", type=int, default=60)
    ap.add_argument("--m2-tag", default="m2"); ap.add_argument("--m2-roles", default="kicker,keeper"); ap.add_argument("--m2-seeds", default="0,1,2")
    ap.add_argument("--cross", action="store_true", help="stack: every head also sees the other heads' members")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--meta-feats", action="store_true", help="m1: add preferred foot and gender as features")
    ap.add_argument("--m1-tag", default="m1", help="m1: member name prefix (m1 -> m1_<target>, m1k_<target>)")
    ap.add_argument("--canon", action="store_true", help="m1: mirror left-footed kicks so all training kicks are right-footed")
    ap.add_argument("--m2-canon", action="store_true", help="m2: same foot canonicalisation for the transformer")
    a = ap.parse_args()
    out = Path(a.out); s7 = out / "s7"; s7.mkdir(exist_ok=True)
    meta, _ = load_meta()
    folds = pd.read_csv(a.folds)
    t0 = time.time()
    if a.stage in ("all", "m1"):
        stage_m1(a, out, s7, meta, folds, t0)
    if a.stage == "m2":
        stage_m2(a, out, s7, meta, folds, t0)
    if a.stage == "all":
        subprocess.run([sys.executable, __file__, "--stage", "m2", "--out", a.out, "--folds", a.folds, "--m2-epochs", str(a.m2_epochs)], check=True)
    if a.stage in ("all", "stack"):
        stage_stack(a, out, s7, meta, folds, t0)

if __name__ == "__main__":
    main()
