from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .detect import BOX_COLS, KP_COLS, PERSON, balls
from .video import ANCHOR_TAG, CLICK_TAG

def _iou(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

def people(det: pd.DataFrame, min_iou: float = 0.5) -> pd.DataFrame:
    dd = det[(det["model"] == "det") & (det["cls"] == PERSON)].copy()
    pp = det[(det["model"] == "pose") & (det["cls"] == PERSON)]
    kp = np.full((len(dd), len(KP_COLS)), np.nan)
    pc = np.full(len(dd), np.nan)
    if len(pp):
        pos = {k: np.asarray(v) for k, v in dd.groupby(["clip", "tag"], sort=False).indices.items()}
        dbox = dd[BOX_COLS].to_numpy(float)
        for key, g in pp.groupby(["clip", "tag"], sort=False):
            rows = pos.get(key)
            if rows is None:
                continue
            a = dbox[rows]
            b = g[BOX_COLS].to_numpy(float)
            ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
            ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
            inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
            area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            iou = inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)
            j = iou.argmax(1); best = iou[np.arange(len(a)), j]
            ok = best >= min_iou
            kp[rows[ok]] = g[KP_COLS].to_numpy(float)[j[ok]]
            pc[rows[ok]] = g["conf"].to_numpy()[j[ok]]
    dd[KP_COLS] = kp
    dd["pose_conf"] = pc
    return dd

FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
ROLES = {0: "kicker", 1: "keeper"}
KP_VIS_MIN = 0.30

def match_click(cands: pd.DataFrame, x: float, y: float, tol_heights: float = 0.75):
    if len(cands) == 0:
        return None
    cx = (cands["x1"] + cands["x2"]) / 2
    cy = (cands["y1"] + cands["y2"]) / 2
    h = np.maximum(cands["y2"] - cands["y1"], 1.0)
    d = np.hypot(cx - x, cy - y) / h
    inside = (cands["x1"] <= x) & (x <= cands["x2"]) & (cands["y1"] <= y) & (y <= cands["y2"])
    if inside.any():
        return d[inside].idxmin()
    if (d <= tol_heights).any():
        return d.idxmin()
    return None

def matched_clicks(frames: pd.DataFrame, det: pd.DataFrame, clicks: pd.DataFrame) -> pd.DataFrame:
    fr = frames[frames["tag"] == CLICK_TAG].set_index("clip")
    pp = people(det)
    pp = pp[pp["tag"] == CLICK_TAG]
    out = []
    for r in clicks.itertuples():
        if r.clip not in fr.index:
            continue
        W, H = fr.loc[r.clip, "width"], fr.loc[r.clip, "height"]
        cands = pp[pp["clip"] == r.clip]
        ik = match_click(cands, r.kicker_x_norm * W, r.kicker_y_norm * H)
        ig = match_click(cands, r.keeper_x_norm * W, r.keeper_y_norm * H)
        out.append({"clip": r.clip, "kicker_idx": ik, "keeper_idx": ig, "n_people": len(cands),
                    "both": ik is not None and ig is not None and ik != ig})
    return pd.DataFrame(out)

def _label_line(cls: int, row, W: int, H: int) -> str:
    cx = (row.x1 + row.x2) / 2 / W
    cy = (row.y1 + row.y2) / 2 / H
    w = (row.x2 - row.x1) / W
    h = (row.y2 - row.y1) / H
    parts = [str(cls), f"{cx:.6f}", f"{cy:.6f}", f"{w:.6f}", f"{h:.6f}"]
    for j in range(17):
        x, y, c = getattr(row, f"kp{j}_x"), getattr(row, f"kp{j}_y"), getattr(row, f"kp{j}_c")
        if np.isfinite(c) and c >= KP_VIS_MIN and 0 <= x <= W and 0 <= y <= H:
            parts += [f"{x / W:.6f}", f"{y / H:.6f}", "2"]
        else:
            parts += ["0", "0", "0"]
    return " ".join(parts)

def build_role_dataset(frames: pd.DataFrame, det: pd.DataFrame, clicks: pd.DataFrame, folds: pd.DataFrame,
                       frames_root, out_dir, val_fold: int = 0) -> Path:
    out_dir = Path(out_dir)
    for s in ("train", "val"):
        (out_dir / "images" / s).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / s).mkdir(parents=True, exist_ok=True)
    mc = matched_clicks(frames, det, clicks)
    mc = mc[mc["both"]]
    fold_of = dict(zip(folds["clip"], folds["fold"]))
    fr = frames[frames["tag"] == CLICK_TAG].set_index("clip")
    pp = people(det)
    pp = pp[pp["tag"] == CLICK_TAG]
    n = {"train": 0, "val": 0}
    for r in mc.itertuples():
        split = "val" if fold_of.get(r.clip, 0) == val_fold else "train"
        W, H = int(fr.loc[r.clip, "width"]), int(fr.loc[r.clip, "height"])
        stem = Path(r.clip).stem
        src = Path(frames_root) / fr.loc[r.clip, "image"]
        shutil.copyfile(src, out_dir / "images" / split / f"{stem}.jpg")
        lines = [_label_line(0, pp.loc[r.kicker_idx], W, H), _label_line(1, pp.loc[r.keeper_idx], W, H)]
        (out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        n[split] += 1
    yaml = out_dir / "kicker_keeper.yaml"
    yaml.write_text(
        f"path: {out_dir.resolve()}\ntrain: images/train\nval: images/val\n"
        f"kpt_shape: [17, 3]\nflip_idx: {FLIP_IDX}\nnames:\n  0: kicker\n  1: keeper\n")
    print(f"role dataset: {n['train']} train / {n['val']} val frames ({len(mc)} of {len(clicks)} clicks matched both)")
    return yaml

def train_role_model(data_yaml, weights="yolo11l-pose.pt", epochs=40, imgsz=1280, batch=8, device=None,
                     project="artifacts/roles", name="kk_pose", **kw) -> Path:
    from ultralytics import YOLO
    from .detect import get_device
    device = device or get_device()
    model = YOLO(weights)
    model.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, device=device, cos_lr=True,
                patience=12, close_mosaic=8, fliplr=0.5, degrees=0.0, scale=0.4, pose=12.0, kobj=1.0,
                project=project, name=name, exist_ok=True, seed=0, plots=False, verbose=False, **kw)
    best = Path(project) / name / "weights" / "best.pt"
    assert best.exists(), "training produced no best.pt"
    return best

def predict_roles_model(weights, frames: pd.DataFrame, frames_root, tags=(ANCHOR_TAG, "f0", "f1", "f2"),
                        imgsz=1280, conf=0.05, batch=16, device=None) -> pd.DataFrame:
    from ultralytics import YOLO
    from .detect import _predict, get_device, results_to_rows
    device = device or get_device()
    model = YOLO(str(weights))
    sub = frames[frames["tag"].isin(tags)].sort_values(["clip", "tag"])
    rows = []
    for c0 in range(0, len(sub), 512):
        chunk = sub.iloc[c0:c0 + 512]
        paths = [str(Path(frames_root) / p) for p in chunk["image"]]
        keys = list(zip(chunk["clip"], chunk["tag"]))
        rows += results_to_rows(_predict(model, paths, imgsz, conf, device, batch), keys, "role")
        print(f"role model {min(c0 + 512, len(sub))}/{len(sub)} frames", flush=True)
    return pd.DataFrame(rows)

def _nearest_box(cands: pd.DataFrame, cx: float, cy: float, h: float):
    if len(cands) == 0:
        return np.nan, np.nan, np.nan
    ox = (cands["x1"] + cands["x2"]) / 2
    oy = (cands["y1"] + cands["y2"]) / 2
    d = np.hypot(ox - cx, oy - cy) / h
    j = d.idxmin()
    oh = max(cands.loc[j, "y2"] - cands.loc[j, "y1"], 1.0)
    return float(d.min()), float((ox[j] - cx) / h), float(oh / h)

def candidate_features(det: pd.DataFrame, frames: pd.DataFrame, tag: str, motion_tags=("t40", "t100")) -> pd.DataFrame:
    pp = people(det)
    bb = balls(det)
    fr = frames.drop_duplicates("clip").set_index("clip")
    rows = []
    for clip, g in pp[pp["tag"] == tag].groupby("clip", sort=False):
        W, H = fr.loc[clip, "width"], fr.loc[clip, "height"]
        cx = ((g["x1"] + g["x2"]) / 2).to_numpy()
        cy = ((g["y1"] + g["y2"]) / 2).to_numpy()
        w = (g["x2"] - g["x1"]).to_numpy()
        h = np.maximum((g["y2"] - g["y1"]).to_numpy(), 1.0)
        conf = g["conf"].to_numpy()
        kpc = np.nan_to_num(g[[f"kp{j}_c" for j in range(17)]].to_numpy(dtype=float))
        n = len(g)
        h_rank = (-h).argsort().argsort()
        c_rank = (-conf).argsort().argsort()
        ball = bb[(bb["clip"] == clip) & (bb["tag"].isin([tag, "f0"]))]
        if len(ball):
            b = ball.sort_values("conf").iloc[-1]
            bx, by = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
        else:
            bx = by = np.nan
        others = {t: pp[(pp["clip"] == clip) & (pp["tag"] == t)] for t in motion_tags}
        for i, (idx, r) in enumerate(g.iterrows()):
            d_other = np.hypot(cx - cx[i], cy - cy[i]) / h[i]
            d_other[i] = np.inf
            row = {"clip": clip, "tag": tag, "det_idx": idx, "n_cands": n,
                   "cx": cx[i] / W, "cy": cy[i] / H, "w": w[i] / W, "h": h[i] / H, "aspect": w[i] / h[i],
                   "conf": conf[i], "h_rank": h_rank[i], "c_rank": c_rank[i],
                   "d_center": np.hypot(cx[i] / W - 0.5, cy[i] / H - 0.5),
                   "d_nn": float(d_other.min()) if n > 1 else np.nan,
                   "kp_conf_mean": float(kpc[i].mean()), "kp_feet_conf": float(kpc[i, 15:17].mean()),
                   "bottom_y": r.y2 / H,
                   "d_ball": float(np.hypot(cx[i] - bx, cy[i] - by) / h[i]) if np.isfinite(bx) else np.nan,
                   "ball_dx": float((bx - cx[i]) / h[i]) if np.isfinite(bx) else np.nan,
                   "ball_dy": float((by - cy[i]) / h[i]) if np.isfinite(bx) else np.nan}
            for t, o in others.items():
                row[f"move_{t}"], row[f"movex_{t}"], row[f"size_{t}"] = _nearest_box(o, cx[i], cy[i], h[i])
            rows.append(row)
    return pd.DataFrame(rows)

def keeper_features(cand: pd.DataFrame, kicker_idx: dict) -> pd.DataFrame:
    cand = cand.copy()
    cand["rel_dx"] = cand["rel_dy"] = cand["rel_h"] = cand["rel_d"] = np.nan
    for clip, g in cand.groupby("clip", sort=False):
        ki = kicker_idx.get(clip)
        if ki is None or ki not in g["det_idx"].values:
            continue
        k = g[g["det_idx"] == ki].iloc[0]
        cand.loc[g.index, "rel_dx"] = (g["cx"] - k["cx"]) / k["h"]
        cand.loc[g.index, "rel_dy"] = (g["cy"] - k["cy"]) / k["h"]
        cand.loc[g.index, "rel_h"] = g["h"] / k["h"]
        cand.loc[g.index, "rel_d"] = np.hypot(g["cx"] - k["cx"], g["cy"] - k["cy"]) / k["h"]
    return cand

PICK_FEATS = ["n_cands", "cx", "cy", "w", "h", "aspect", "conf", "h_rank", "c_rank", "d_center", "d_nn",
              "kp_conf_mean", "kp_feet_conf", "bottom_y", "d_ball", "ball_dx", "ball_dy",
              "move_t40", "movex_t40", "size_t40", "move_t100", "movex_t100", "size_t100"]
KEEP_FEATS = PICK_FEATS + ["rel_dx", "rel_dy", "rel_h", "rel_d"]

def fit_picker_crossfit(cand: pd.DataFrame, label: pd.Series, folds: pd.DataFrame, feats: list[str],
                        seed: int = 0) -> np.ndarray:
    import lightgbm as lgb
    fold_of = dict(zip(folds["clip"], folds["fold"]))
    f = cand["clip"].map(fold_of).fillna(-1).astype(int).to_numpy()
    X = cand[feats].to_numpy(dtype=float)
    y = label.to_numpy()
    prob = np.zeros(len(cand))
    n_private = 0
    params = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0, random_state=seed, verbose=-1)
    for k in sorted(set(f) - {-1}):
        tr = (f != k) & (f != -1) & np.isfinite(y)
        if tr.sum() < 10 or len(set(y[tr])) < 2:
            continue
        m = lgb.LGBMClassifier(**params).fit(X[tr], y[tr])
        if (f == k).any():
            prob[f == k] = m.predict_proba(X[f == k])[:, 1]
        if (f == -1).any():
            prob[f == -1] += m.predict_proba(X[f == -1])[:, 1]
        n_private += 1
    if n_private:
        prob[f == -1] /= n_private
    return prob

def pick_argmax(cand: pd.DataFrame, prob: np.ndarray) -> dict:
    s = cand.assign(p=prob)
    return s.loc[s.groupby("clip")["p"].idxmax(), ["clip", "det_idx"]].set_index("clip")["det_idx"].to_dict()

def ball_rule(cand: pd.DataFrame) -> dict:
    out = {}
    for clip, g in cand.groupby("clip", sort=False):
        g = g[np.isfinite(g["d_ball"])]
        if len(g) == 0:
            continue
        s = g["d_ball"] - 0.2 * g["move_t40"].fillna(0)
        out[clip] = int(g.loc[s.idxmin(), "det_idx"])
    return out

def model_role_boxes(role_det: pd.DataFrame, tag: str, cls: int, min_conf: float = 0.3) -> dict:
    out = {}
    g = role_det[(role_det["tag"] == tag) & (role_det["cls"] == cls) & (role_det["conf"] >= min_conf)]
    for clip, s in g.groupby("clip", sort=False):
        r = s.loc[s["conf"].idxmax()]
        out[clip] = (r[BOX_COLS].to_numpy(dtype=float), float(r["conf"]))
    return out

def vote_roles(det: pd.DataFrame, cand: pd.DataFrame, picker_idx: dict, keeper_idx: dict, ball_idx: dict,
               role_det: pd.DataFrame | None, tag: str) -> pd.DataFrame:
    pp = people(det)
    rows = []
    mk = model_role_boxes(role_det, tag, 0) if role_det is not None else {}
    mg = model_role_boxes(role_det, tag, 1) if role_det is not None else {}
    for clip in cand["clip"].unique():
        for role, idx_map, model_map in (("kicker", picker_idx, mk), ("keeper", keeper_idx, mg)):
            pi = idx_map.get(clip)
            pbox = pp.loc[pi, BOX_COLS].to_numpy(dtype=float) if pi is not None else None
            mbox, mconf = model_map.get(clip, (None, 0.0))
            agree_model = pbox is not None and mbox is not None and _iou(pbox, mbox) > 0.5
            bi = ball_idx.get(clip) if role == "kicker" else None
            agree_ball = pbox is not None and bi is not None and bi == pi
            if mbox is not None and mconf >= 0.3:
                box, src = mbox, "model" if not agree_model else "model+picker"
            elif pbox is not None:
                box, src = pbox, "picker+ball" if agree_ball else "picker"
            else:
                box, src = None, "none"
            if box is None:
                rows.append({"clip": clip, "tag": tag, "role": role, "source": "none"})
                continue
            g = pp[(pp["clip"] == clip) & (pp["tag"] == tag)]
            best, bi_ = 0.0, None
            for i, r in g.iterrows():
                v = _iou(box, r[BOX_COLS].to_numpy(dtype=float))
                if v > best:
                    best, bi_ = v, i
            row = {"clip": clip, "tag": tag, "role": role, "source": src, "agree_model": bool(agree_model),
                   "agree_ball": bool(agree_ball), "model_conf": mconf,
                   "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]}
            if bi_ is not None:
                row.update(g.loc[bi_, KP_COLS].to_dict())
            rows.append(row)
    return pd.DataFrame(rows)

LATE_TAGS = ["a23", "t16", "t12", "t08", "f2", "f1", "f0"]

def track_roles(det: pd.DataFrame, roles: pd.DataFrame, tags=LATE_TAGS, max_step=0.35, min_conf=0.10) -> pd.DataFrame:
    pp = people(det)
    pp = pp[pp["conf"] >= min_conf]
    by = {k: g for k, g in pp.groupby(["clip", "tag"], sort=False)}
    rows = []
    for (clip, role), g in roles[roles["tag"] == tags[0]].groupby(["clip", "role"], sort=False):
        r0 = g.iloc[0]
        if not np.isfinite(r0.get("x1", np.nan)):
            continue
        prev = np.array([r0.x1, r0.y1, r0.x2, r0.y2], float)
        last_tag_idx = 0
        rows.append({"clip": clip, "tag": tags[0], "role": role, "tracked": True, "x1": prev[0], "y1": prev[1], "x2": prev[2], "y2": prev[3],
                     **{c: r0.get(c, np.nan) for c in KP_COLS}})
        for ti, tag in enumerate(tags[1:], 1):
            cand = by.get((clip, tag))
            h = max(prev[3] - prev[1], 8.0)
            pc = (prev[:2] + prev[2:]) / 2
            if cand is None or len(cand) == 0:
                rows.append({"clip": clip, "tag": tag, "role": role, "tracked": False})
                continue
            cc = np.stack([(cand["x1"] + cand["x2"]) / 2, (cand["y1"] + cand["y2"]) / 2], 1)
            d = np.hypot(*(cc - pc).T) / h - 0.1 * cand["conf"].to_numpy()
            j = int(np.argmin(d))
            allowed = max_step * (ti - last_tag_idx)
            if np.hypot(*(cc[j] - pc)) / h <= allowed:
                r = cand.iloc[j]
                prev = np.array([r.x1, r.y1, r.x2, r.y2], float)
                last_tag_idx = ti
                rows.append({"clip": clip, "tag": tag, "role": role, "tracked": True, "x1": prev[0], "y1": prev[1], "x2": prev[2], "y2": prev[3],
                             **{c: r[c] for c in KP_COLS}})
            else:
                rows.append({"clip": clip, "tag": tag, "role": role, "tracked": False})
    return pd.DataFrame(rows)
