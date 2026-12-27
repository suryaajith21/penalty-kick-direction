import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _common
from pk.data import KICK, load_meta
from pk.features import mirror_features
from pk.features_kin import kin_features
from pk.models import _lgbm, oof_gbdt, score_oof

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["kick_direction", "goalkeeper_direction", "goal_outcome"]

def kick_metrics(res: pd.DataFrame) -> dict:
    pub = res[res["split"] == "public"]
    P = pub[["p0", "p1", "p2"]].to_numpy(); y = pub["y"].to_numpy()
    pred = np.asarray(KICK)[P.argmax(1)]
    lr = np.isin(y, ["left", "right"])
    predb = np.where(P[:, 0] >= P[:, 2], "left", "right")
    out = score_oof(res, "kick_direction")
    out["acc_lr_3class"] = round(float((pred[lr] == y[lr]).mean()), 4)
    out["acc_lr_binary"] = round(float((predb[lr] == y[lr]).mean()), 4)
    out["middle_recall"] = round(float((pred[y == "middle"] == "middle").mean()), 4)
    out["middle_pred_rate"] = round(float((pred == "middle").mean()), 4)
    out["n_lr"] = int(lr.sum()); out["n_mid"] = int((y == "middle").sum())
    return out

def importances(F, meta, folds, feats, target, seeds=(0, 1, 2)):
    from pk.data import GK, GOAL, encode
    classes = {"kick_direction": KICK, "goalkeeper_direction": GK, "goal_outcome": GOAL}[target]
    df = F.merge(meta[["clip", "split", "preferred_foot", "gender", target]].rename(columns={target: "y"}), on="clip", how="inner")
    df = df[df["split"] == "public"].reset_index(drop=True)
    df["pf"] = (df["preferred_foot"] == "right").astype(float); df["male"] = (df["gender"] == "M").astype(float)
    cols = list(feats) + ["pf", "male"]
    X = df[cols].to_numpy(float); Xm = mirror_features(df[cols]).assign(pf=1 - df["pf"]).to_numpy(float)
    y = encode(df["y"], classes); ym = np.array([2, 1, 0])[y] if len(classes) == 3 else y
    left = df["pf"].to_numpy() == 0
    X = np.where(left[:, None], Xm, X); y = np.where(left, ym, y)
    imp = np.zeros(len(cols))
    for s in seeds:
        m = _lgbm(len(classes), s, importance_type="gain").fit(X, y)
        imp += m.booster_.feature_importance(importance_type="gain")
    imp /= imp.sum()
    return pd.Series(imp, index=cols).sort_values(ascending=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--thresh", type=float, default=0.005)
    ap.add_argument("--tag", default="m1a")
    a = ap.parse_args()
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    out = ROOT / "artifacts"; s7 = out / "s7"
    t0 = time.time()
    meta, _ = load_meta(); folds = pd.read_csv(out / "folds.csv")
    P = pd.read_parquet(out / "s5" / "pose_hq.parquet"); tr = pd.read_parquet(out / "s2" / "tracks.parquet")
    frames = pd.read_parquet(out / "s0" / "frames.parquet"); cam = pd.read_parquet(out / "s3" / "camera.parquet")
    ball_crops = pd.read_parquet(s7 / "ball_crops.parquet"); ball_full = pd.read_parquet(s7 / "ball.parquet")
    far_path = work / "far_tracks.parquet"
    if far_path.exists():
        far = pd.read_parquet(far_path)
    else:
        from pk.detect import load_detections
        from pk.roles import track_roles
        det = load_detections(out / "colab_s1")
        roles = tr[(tr["tag"] == "a23") & (tr["role"] == "kicker")]
        far = track_roles(det, roles, tags=["a23", "t24", "t40", "t60", "t100"], max_step=0.6)
        far.to_parquet(far_path, index=False)
    print(f"[{time.time()-t0:.0f}s] far tracks: tracked per tag", far[far["role"] == "kicker"].groupby("tag")["tracked"].mean().round(3).to_dict(), flush=True)
    kin_path = work / "features_kin.parquet"
    if kin_path.exists():
        K = pd.read_parquet(kin_path)
    else:
        K = kin_features(P, tr, frames, meta, camera=cam, ball_crops=ball_crops, ball_full=ball_full, far_tracks=far)
        K.to_parquet(kin_path, index=False)
    kin = [c for c in K.columns if c != "clip"]
    print(f"[{time.time()-t0:.0f}s] kin features {K.shape}; ball src counts {K['kin_ball_src_F'].value_counts(dropna=False).to_dict()}", flush=True)
    print("kicking-foot agreement with preferred_foot (f2->f0, t12->f0):",
          {c: round(float(K[c].mean()), 3) for c in K.columns if c.startswith("kin_kf_agree")}, flush=True)
    nan_rate = K[kin].isna().mean()
    print("median NaN rate over kin cols", round(float(nan_rate.median()), 3), "; worst 5:", nan_rate.sort_values(ascending=False).head(5).round(2).to_dict(), flush=True)
    F = pd.read_parquet(s7 / "features.parquet")
    base = [c for c in F.columns if c != "clip"]; base_k = [c for c in base if not c.startswith("gk_")]
    F2 = F.merge(K, on="clip", how="left")
    new, new_k = base + kin, base_k + kin
    res = {}
    res["m1c"] = pd.read_parquet(work / "repro_m1c_kick_direction.parquet") if (work / "repro_m1c_kick_direction.parquet").exists() else pd.read_parquet(s7 / "m1c_kick_direction.parquet")
    res["m1ck"] = pd.read_parquet(work / "repro_m1ck_kick_direction.parquet") if (work / "repro_m1ck_kick_direction.parquet").exists() else pd.read_parquet(s7 / "m1ck_kick_direction.parquet")
    for n, cols in (("m1a", new), ("m1ak", new_k)):
        p = work / f"{n}_kick_direction.parquet"
        res[n] = pd.read_parquet(p) if p.exists() else oof_gbdt(F2, meta, folds, cols, "kick_direction", mirror=True, seeds=(0, 1, 2), canon=True)
        print(f"[{time.time()-t0:.0f}s] {n} kick done", flush=True)
    report = {n: kick_metrics(r) for n, r in res.items()}
    for n, m in report.items():
        print(n, m, flush=True)
    for n in ("m1a", "m1ak"):
        res[n].to_parquet(work / f"{n}_kick_direction.parquet", index=False)
    imp = importances(F2, meta, folds, new, "kick_direction")
    imp.to_csv(work / "importance_m1a_kick.csv")
    imp_new = imp[imp.index.str.startswith("kin_")]
    print(f"[{time.time()-t0:.0f}s] gain share of kin features: {imp_new.sum():.3f} ({len(imp_new)} cols of {len(imp)}); "
          f"kin cols in top 20: {int(imp.head(20).index.str.startswith('kin_').sum())}", flush=True)
    print("top 25 overall:\n" + imp.head(25).round(4).to_string(), flush=True)
    print("top 25 kin:\n" + imp_new.head(25).round(4).to_string(), flush=True)
    report["importance_kin_share"] = round(float(imp_new.sum()), 4)
    report["top_kin"] = imp_new.head(25).round(4).to_dict(); report["top_all"] = imp.head(25).round(4).to_dict()
    gain = report["m1a"]["acc"] - report["m1c"]["acc"]; gain_k = report["m1ak"]["acc"] - report["m1ck"]["acc"]
    report["gain_all"] = round(gain, 4); report["gain_kicker_only"] = round(gain_k, 4)
    print(f"gain all-feats {gain:+.4f}, kicker-only {gain_k:+.4f}", flush=True)
    if a.write and max(gain, gain_k) >= a.thresh:
        print(f"gate cleared (thresh {a.thresh}): writing {a.tag} members", flush=True)
        for t in TARGETS:
            r = res["m1a"] if t == "kick_direction" else oof_gbdt(F2, meta, folds, new, t, mirror=True, seeds=(0, 1, 2), canon=True)
            p = s7 / f"{a.tag}_{t}.parquet"; assert not p.exists(), p
            r.to_parquet(p, index=False); report[f"{a.tag}_{t}"] = score_oof(r, t); print(f"[{time.time()-t0:.0f}s] wrote {p}: {report[f'{a.tag}_{t}']}", flush=True)
        p = s7 / f"{a.tag}k_kick_direction.parquet"; assert not p.exists(), p
        res["m1ak"].to_parquet(p, index=False); print("wrote", p, flush=True)
        F2.to_parquet(s7 / f"features_{a.tag}.parquet", index=False)
        json.dump(report, open(s7 / f"report_{a.tag}.json", "w"), indent=1)
    json.dump(report, open(work / f"report_{a.tag}.json", "w"), indent=1)
    print(f"[{time.time()-t0:.0f}s] done", flush=True)

if __name__ == "__main__":
    main()
