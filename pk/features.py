from __future__ import annotations

import re

import cv2
import numpy as np
import pandas as pd

from .pose_hq import HALPE26_NAMES

J = {n: i for i, n in enumerate(HALPE26_NAMES)}
LATE = ["f0", "f1", "f2", "t08", "t12", "t16", "a23"]

def kicker_axes(kicker_box, keeper_box):
    k = np.array([(kicker_box[0] + kicker_box[2]) / 2, kicker_box[3]])
    g = np.array([(keeper_box[0] + keeper_box[2]) / 2, keeper_box[3]])
    u = g - k
    n = np.linalg.norm(u)
    u = u / n if n > 1e-6 else np.array([0.0, -1.0])
    l = np.array([u[1], -u[0]])
    return u, l, n

def _angle_lf(v, u, l):
    return float(np.degrees(np.arctan2(v @ l, v @ u)))

def pose_features(P: pd.DataFrame, boxes: pd.DataFrame, tags=LATE, min_conf=0.25, camera: pd.DataFrame | None = None,
                  ball: pd.DataFrame | None = None) -> pd.DataFrame:
    bx = boxes.set_index(["clip", "tag", "role"])
    bt = ball.set_index(["clip", "tag"]) if ball is not None else None
    pk = P[P["role"] == "kicker"].set_index(["clip", "tag"])
    pg = P[P["role"] == "keeper"].set_index(["clip", "tag"])
    rows = []
    for clip in P["clip"].unique():
        row = {"clip": clip}
        try:
            kb = bx.loc[(clip, "a23", "kicker")][["x1", "y1", "x2", "y2"]].to_numpy(float)
            gb = bx.loc[(clip, "a23", "keeper")][["x1", "y1", "x2", "y2"]].to_numpy(float)
        except KeyError:
            rows.append(row)
            continue
        u, l, dist = kicker_axes(kb, gb)
        kh = max(kb[3] - kb[1], 8.0)
        row["kick_keeper_dist_h"] = dist / kh
        row["u_img_angle"] = float(np.degrees(np.arctan2(u[1], u[0])))
        for tag in tags:
            if (clip, tag) not in pk.index:
                continue
            p = pk.loc[(clip, tag)]
            if isinstance(p, pd.DataFrame):
                p = p.iloc[0]
            def pt(n):
                return np.array([p[f"{n}_x"], p[f"{n}_y"]], float)
            def ok(*names):
                return all(p[f"{n}_c"] >= min_conf for n in names)
            s = f"_{tag}"
            hipc = (pt("lhip") + pt("rhip")) / 2
            scale = max(np.linalg.norm(hipc - (pt("lank") + pt("rank")) / 2), 8.0)
            for side in ("l", "r"):
                ank, toe, heel, knee, hip = pt(f"{side}ank"), pt(f"{side}bigtoe"), pt(f"{side}heel"), pt(f"{side}knee"), pt(f"{side}hip")
                if ok(f"{side}bigtoe", f"{side}heel"):
                    row[f"{side}foot_angle{s}_L"] = _angle_lf(toe - heel, u, l)
                if ok(f"{side}ank", f"{side}knee"):
                    row[f"{side}shank_angle{s}_L"] = _angle_lf(ank - knee, u, l)
                if ok(f"{side}knee", f"{side}hip"):
                    row[f"{side}thigh_angle{s}_L"] = _angle_lf(knee - hip, u, l)
                if ok(f"{side}ank"):
                    d = (ank - hipc) / scale
                    row[f"{side}ank_lat{s}_L"], row[f"{side}ank_fwd{s}_F"] = float(d @ l), float(d @ u)
                if ok(f"{side}ank", f"{side}knee", f"{side}hip"):
                    a, b = hip - knee, ank - knee
                    row[f"{side}knee_flex{s}_F"] = float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6), -1, 1))))
            if ok("lhip", "rhip"):
                row[f"hip_line{s}_L"] = _angle_lf(pt("lhip") - pt("rhip"), u, l)
                row[f"hip_width{s}_F"] = float(np.linalg.norm(pt("lhip") - pt("rhip")) / scale)
            if ok("lsho", "rsho"):
                row[f"sho_line{s}_L"] = _angle_lf(pt("lsho") - pt("rsho"), u, l)
                shoc = (pt("lsho") + pt("rsho")) / 2
                d = (shoc - hipc) / scale
                row[f"trunk_lat{s}_L"], row[f"trunk_fwd{s}_F"] = float(d @ l), float(d @ u)
            if ok("lank", "rank"):
                d = (pt("lank") - pt("rank")) / scale
                row[f"stance_lat{s}_L"], row[f"stance_fwd{s}_F"] = float(d @ l), float(d @ u)
            row[f"kp_conf{s}_F"] = float(np.mean([p[f"{n}_c"] for n in HALPE26_NAMES]))
            if bt is not None and (clip, tag) in bt.index:
                b = bt.loc[(clip, tag)]
                if isinstance(b, pd.DataFrame):
                    b = b.iloc[0]
                ballc = np.array([b["bx"], b["by"]], float)
                d = (ballc - hipc) / scale
                row[f"ball_lat{s}_L"], row[f"ball_fwd{s}_F"] = float(d @ l), float(d @ u)
                row[f"ball_size{s}_F"] = float(max(b["bw"], b["bh"]) / scale)
                row[f"ball_found{s}_F"] = 1.0
                for side in ("l", "r"):
                    if ok(f"{side}ank"):
                        d = (ballc - pt(f"{side}ank")) / scale
                        row[f"ball_{side}ank_lat{s}_L"], row[f"ball_{side}ank_fwd{s}_F"] = float(d @ l), float(d @ u)
            else:
                row[f"ball_found{s}_F"] = 0.0
            if (clip, tag) in pg.index:
                g = pg.loc[(clip, tag)]
                if isinstance(g, pd.DataFrame):
                    g = g.iloc[0]
                if g["lhip_c"] >= min_conf and g["rhip_c"] >= min_conf and g["lank_c"] >= min_conf and g["rank_c"] >= min_conf:
                    ghip = np.array([(g["lhip_x"] + g["rhip_x"]) / 2, (g["lhip_y"] + g["rhip_y"]) / 2])
                    gank = np.array([(g["lank_x"] + g["rank_x"]) / 2, (g["lank_y"] + g["rank_y"]) / 2])
                    gh = max(abs(g["lank_y"] - g["lhip_y"]) * 2, 8.0)
                    row[f"gk_lean{s}_L"] = float(((ghip - gank) @ l) / gh)
                    row[f"gk_hip_off{s}_L"] = float(((ghip - np.array([(gb[0] + gb[2]) / 2, gb[3]])) @ l) / gh)
        cam = None
        if camera is not None:
            cam = camera[camera["clip"] == clip].set_index("tag")
        gh = max(gb[3] - gb[1], 8.0)
        ref = None
        prev = None
        seq = ["a23", "t16", "t12", "t08", "f2", "f1", "f0"]
        for i_t, tag in enumerate(seq):
            try:
                b = bx.loc[(clip, tag, "keeper")][["x1", "y1", "x2", "y2"]].to_numpy(float)
            except KeyError:
                prev = None
                continue
            if not np.isfinite(b).all():
                prev = None
                continue
            pt = np.array([[(b[0] + b[2]) / 2, b[3]]], np.float32)
            if cam is not None and tag in cam.index:
                H = np.array([[cam.loc[tag, f"h{i}{j}"] for j in range(3)] for i in range(3)], np.float64)
                pt = cv2.perspectiveTransform(pt.reshape(-1, 1, 2), H).reshape(-1, 2)
            pt = pt.reshape(2)
            if ref is None:
                ref = pt
            d = (pt - ref) / gh
            row[f"gk_disp_lat_{tag}_L"], row[f"gk_disp_fwd_{tag}_F"] = float(d @ l), float(d @ u)
            row[f"gk_boxw_{tag}_F"] = float((b[2] - b[0]) / gh)
            if prev is not None:
                v = (pt - prev) / gh
                row[f"gk_vel_lat_{tag}_L"], row[f"gk_vel_fwd_{tag}_F"] = float(v @ l), float(v @ u)
            prev = pt
        ref = None; prev = None; path = []
        for tag in seq:
            try:
                b = bx.loc[(clip, tag, "kicker")][["x1", "y1", "x2", "y2"]].to_numpy(float)
            except KeyError:
                prev = None
                continue
            if not np.isfinite(b).all():
                prev = None
                continue
            pt = np.array([[(b[0] + b[2]) / 2, b[3]]], np.float32)
            if cam is not None and tag in cam.index:
                H = np.array([[cam.loc[tag, f"h{i}{j}"] for j in range(3)] for i in range(3)], np.float64)
                pt = cv2.perspectiveTransform(pt.reshape(-1, 1, 2), H).reshape(-1, 2)
            pt = pt.reshape(2)
            if ref is None:
                ref = pt
            d = (pt - ref) / kh
            row[f"kk_disp_lat_{tag}_L"], row[f"kk_disp_fwd_{tag}_F"] = float(d @ l), float(d @ u)
            if prev is not None:
                v = (pt - prev) / kh
                row[f"kk_vel_lat_{tag}_L"], row[f"kk_vel_fwd_{tag}_F"] = float(v @ l), float(v @ u)
                if np.linalg.norm(v) > 1e-3:
                    row[f"kk_dir_{tag}_L"] = float(np.degrees(np.arctan2(v @ l, v @ u)))
            prev = pt; path.append((tag, pt))
        if len(path) >= 3:
            (t0_, p0), (t1_, p1), (t2_, p2) = path[0], path[len(path) // 2], path[-1]
            v1, v2 = (p1 - p0) / kh, (p2 - p1) / kh
            if np.linalg.norm(v1) > 1e-3 and np.linalg.norm(v2) > 1e-3:
                a1 = np.degrees(np.arctan2(v1 @ l, v1 @ u)); a2 = np.degrees(np.arctan2(v2 @ l, v2 @ u))
                row["kk_approach_L"] = float(a1); row["kk_approach_late_L"] = float(a2)
                row["kk_curve_L"] = float((a2 - a1 + 180) % 360 - 180)
            row["kk_runup_len_F"] = float(np.linalg.norm(p2 - p0) / kh)
        rows.append(row)
    return pd.DataFrame(rows)

SIDE_RE = re.compile(r"^(ball_)?([lr])(foot_angle|shank_angle|thigh_angle|ank_lat|ank_fwd|knee_flex)(_.*)$")

def _counterpart(c: str):
    m = SIDE_RE.match(c)
    if not m:
        return None
    return f"{m.group(1) or ''}{'r' if m.group(2) == 'l' else 'l'}{m.group(3)}{m.group(4)}"

def mirror_features(F: pd.DataFrame) -> pd.DataFrame:
    M = F.copy()
    for c in F.columns:
        cp = _counterpart(c)
        if cp is not None and cp in F.columns:
            M[c] = F[cp].to_numpy()
    for c in M.columns:
        if c.endswith("_L") or c == "u_img_angle":
            M[c] = -M[c]
    return M

def ball_table(ball_dets: pd.DataFrame, tracks: pd.DataFrame, max_dist_h: float = 1.5) -> pd.DataFrame:
    k = tracks[tracks["role"] == "kicker"][["clip", "tag", "x1", "y1", "x2", "y2"]].rename(columns={"x1": "kx1", "y1": "ky1", "x2": "kx2", "y2": "ky2"})
    m = ball_dets.merge(k, on=["clip", "tag"])
    kh = (m["ky2"] - m["ky1"]).clip(lower=8.0)
    m["bx"] = (m["x1"] + m["x2"]) / 2; m["by"] = (m["y1"] + m["y2"]) / 2
    m["bw"] = m["x2"] - m["x1"]; m["bh"] = m["y2"] - m["y1"]
    d = np.hypot(m["bx"] - (m["kx1"] + m["kx2"]) / 2, m["by"] - m["ky2"]) / kh
    m = m[d <= max_dist_h].sort_values("conf", ascending=False).drop_duplicates(["clip", "tag"])
    return m[["clip", "tag", "bx", "by", "bw", "bh", "conf"]].reset_index(drop=True)
