from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .features import _angle_lf, kicker_axes
from .pose_hq import HALPE26_NAMES

ANCH = ["f0", "t08", "t12", "t16", "a23"]
SEQ = ["a23", "t16", "t12", "t08", "f2", "f1", "f0"]
FAR = ["t100", "t60", "t40", "t24", "a23"]
VEL_PAIRS = [("f2", "f0"), ("t12", "f0")]
DELTA_PAIRS = [("t16", "f0"), ("a23", "f0")]
XHAT = np.array([1.0, 0.0]); YHAT = np.array([0.0, 1.0])

def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0

def _interior(a, b, c):
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-6:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / n, -1, 1))))

def _h_of(cam_clip: pd.DataFrame | None, tag: str):
    if cam_clip is None or tag not in cam_clip.index:
        return None
    H = np.array([[cam_clip.loc[tag, f"h{i}{j}"] for j in range(3)] for i in range(3)], np.float64)
    return H if np.isfinite(H).all() else None

def _warp(pts: np.ndarray, H):
    if H is None:
        return pts
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)

def kin_features(P: pd.DataFrame, tracks: pd.DataFrame, frames: pd.DataFrame, meta: pd.DataFrame,
                 camera: pd.DataFrame | None = None, ball_crops: pd.DataFrame | None = None,
                 ball_full: pd.DataFrame | None = None, far_tracks: pd.DataFrame | None = None,
                 min_conf: float = 0.25, toe_conf: float = 0.20, ball_conf: float = 0.10) -> pd.DataFrame:
    xcols = [f"{n}_x" for n in HALPE26_NAMES]; ycols = [f"{n}_y" for n in HALPE26_NAMES]; ccols = [f"{n}_c" for n in HALPE26_NAMES]
    J = {n: i for i, n in enumerate(HALPE26_NAMES)}
    pk = P[P["role"] == "kicker"].drop_duplicates(["clip", "tag"]).set_index(["clip", "tag"]).sort_index()
    bx = tracks.drop_duplicates(["clip", "tag", "role"]).set_index(["clip", "tag", "role"]).sort_index()
    ts = frames.drop_duplicates(["clip", "tag"]).set_index(["clip", "tag"])["t_s"]
    pf = meta.set_index("clip")["preferred_foot"]
    cams = {c: g.set_index("tag") for c, g in camera.groupby("clip", sort=False)} if camera is not None else {}
    bc = ball_crops[ball_crops["conf"] >= ball_conf].drop_duplicates(["clip", "tag"]).set_index(["clip", "tag"]) if ball_crops is not None else None
    bf = ball_full.drop_duplicates(["clip", "tag"]).set_index(["clip", "tag"]) if ball_full is not None else None
    ft = far_tracks[(far_tracks["role"] == "kicker") & far_tracks["tracked"].astype(bool)].drop_duplicates(["clip", "tag"]).set_index(["clip", "tag"]) if far_tracks is not None else None
    rows = []
    for clip in P["clip"].unique():
        row = {"clip": clip}
        try:
            kb = bx.loc[(clip, "a23", "kicker")][["x1", "y1", "x2", "y2"]].to_numpy(float)
            gb = bx.loc[(clip, "a23", "keeper")][["x1", "y1", "x2", "y2"]].to_numpy(float)
        except KeyError:
            rows.append(row); continue
        if not (np.isfinite(kb).all() and np.isfinite(gb).all()):
            rows.append(row); continue
        u, l, _ = kicker_axes(kb, gb)
        h = max(kb[3] - kb[1], 8.0)
        cam = cams.get(clip)
        ks, ps = ("r", "l") if pf.get(clip, "right") == "right" else ("l", "r")
        row["kin_pf_right_F"] = 1.0 if ks == "r" else 0.0
        K, C, T = {}, {}, {}
        for tag in SEQ:
            if (clip, tag) not in pk.index:
                continue
            p = pk.loc[(clip, tag)]
            xy = np.stack([p[xcols].to_numpy(float), p[ycols].to_numpy(float)], 1)
            if not np.isfinite(xy).all():
                continue
            K[tag] = _warp(xy, _h_of(cam, tag)); C[tag] = p[ccols].to_numpy(float)
            T[tag] = float(ts.get((clip, tag), np.nan))
        if "f0" not in K and "f1" in K:
            K["f0"], C["f0"], T["f0"] = K["f1"], C["f1"], T["f1"]
        if not K:
            rows.append(row); continue

        def pt(tag, name):
            return K[tag][J[name]]

        def ok(tag, *names, thr=min_conf):
            return tag in K and all(C[tag][J[n]] >= (toe_conf if n.endswith(("toe", "heel")) else thr) for n in names)

        def dt(a, b):
            return T.get(b, np.nan) - T.get(a, np.nan)

        gk = _warp(np.array([[(gb[0] + gb[2]) / 2, gb[3]]]), _h_of(cam, "a23"))[0]
        balls = []
        src = 0
        for tbl, s in ((bc, 2), (bf, 1)):
            if tbl is None:
                continue
            for tag in SEQ:
                if (clip, tag) in tbl.index:
                    b = tbl.loc[(clip, tag)]
                    balls.append(_warp(np.array([[b["bx"], b["by"]]]), _h_of(cam, tag))[0])
            if balls:
                src = s; break
        if balls:
            B = np.median(np.stack(balls), 0); row["kin_ball_ntags_F"] = float(len(balls))
        elif ok("f0", f"{ks}bigtoe"):
            B = pt("f0", f"{ks}bigtoe"); row["kin_ball_ntags_F"] = 0.0
        elif ok("f0", f"{ks}ank"):
            B = pt("f0", f"{ks}ank"); row["kin_ball_ntags_F"] = 0.0
        else:
            B = None
        row["kin_ball_src_F"] = float(src)
        if B is not None:
            g = gk - B; n = np.linalg.norm(g)
            g = g / n if n > 1e-6 else u
            gl = np.array([g[1], -g[0]])
            row["kin_ball_goal_dist_F"] = float(n / h)
            row["kin_goal_dir_cos_L"] = float(g @ XHAT); row["kin_goal_dir_sin_F"] = float(g @ YHAT)
        else:
            g, gl = u, l

        ang_img = {}
        for tag in ANCH:
            if tag not in K:
                continue
            s = f"_{tag}"
            if ok(tag, f"{ps}heel", f"{ps}bigtoe"):
                v = pt(tag, f"{ps}bigtoe") - pt(tag, f"{ps}heel"); nv = np.linalg.norm(v)
                if nv > 1e-6:
                    row[f"kin_pfoot_cos{s}_L"] = float(v @ XHAT / nv); row[f"kin_pfoot_sin{s}_F"] = float(v @ YHAT / nv)
                    row[f"kin_pfoot_goal{s}_L"] = _angle_lf(v, g, gl)
                    row[f"kin_pfoot_len{s}_F"] = float(nv / h)
            if B is not None:
                for jn, nm in ((f"{ps}ank", "pank"), (f"{ps}bigtoe", "ptoe"), (f"{ks}ank", "kank"), (f"{ks}bigtoe", "ktoe")):
                    if ok(tag, jn):
                        d = (pt(tag, jn) - B) / h
                        row[f"kin_{nm}_lat{s}_L"], row[f"kin_{nm}_fwd{s}_F"] = float(d @ l), float(d @ u)
                        row[f"kin_{nm}_dx{s}_L"], row[f"kin_{nm}_dy{s}_F"] = float(d[0]), float(d[1])
                        row[f"kin_{nm}_dist{s}_F"] = float(np.linalg.norm(d))
            if ok(tag, "lsho", "rsho"):
                v = pt(tag, "rsho") - pt(tag, "lsho"); nv = np.linalg.norm(v)
                if nv > 1e-6:
                    row[f"kin_sho_cos{s}_L"] = float(v @ XHAT / nv); row[f"kin_sho_sin{s}_F"] = float(v @ YHAT / nv)
                    row[f"kin_sho_w{s}_F"] = float(nv / h)
                    ang_img.setdefault(tag, {})["sho"] = float(np.degrees(np.arctan2(v[1], v[0])))
                    ang_img[tag]["sho_lf"] = _angle_lf(v, u, l)
            if ok(tag, "lhip", "rhip"):
                v = pt(tag, "rhip") - pt(tag, "lhip"); nv = np.linalg.norm(v)
                if nv > 1e-6:
                    row[f"kin_hip_cos{s}_L"] = float(v @ XHAT / nv); row[f"kin_hip_sin{s}_F"] = float(v @ YHAT / nv)
                    row[f"kin_hip_w{s}_F"] = float(nv / h)
                    ang_img.setdefault(tag, {})["hip"] = float(np.degrees(np.arctan2(v[1], v[0])))
                    ang_img[tag]["hip_lf"] = _angle_lf(v, u, l)
            if f"kin_sho_w{s}_F" in row and f"kin_hip_w{s}_F" in row:
                row[f"kin_sho_hip_ratio{s}_F"] = row[f"kin_sho_w{s}_F"] / max(row[f"kin_hip_w{s}_F"], 1e-3)
                row[f"kin_twist{s}_L"] = float(_wrap(ang_img[tag]["sho_lf"] - ang_img[tag]["hip_lf"]))
            for side, nm in ((ks, "k"), (ps, "p")):
                if ok(tag, f"{side}hip", f"{side}knee", f"{side}ank"):
                    row[f"kin_{nm}knee{s}_F"] = _interior(pt(tag, f"{side}hip"), pt(tag, f"{side}knee"), pt(tag, f"{side}ank"))
                if ok(tag, f"{side}hip", f"{side}knee", "lsho", "rsho", "lhip", "rhip"):
                    hipc = (pt(tag, "lhip") + pt(tag, "rhip")) / 2; shoc = (pt(tag, "lsho") + pt(tag, "rsho")) / 2
                    row[f"kin_{nm}hip{s}_F"] = _interior(shoc, hipc, pt(tag, f"{side}knee"))
            if ok(tag, f"{ks}ank", f"{ks}bigtoe"):
                row[f"kin_ktoe_dy{s}_F"] = float((pt(tag, f"{ks}bigtoe")[1] - pt(tag, f"{ks}ank")[1]) / h)
                row[f"kin_ktoe_lat{s}_L"] = float(((pt(tag, f"{ks}bigtoe") - pt(tag, f"{ks}ank")) @ l) / h)
            if ok(tag, f"{ks}heel", f"{ks}bigtoe"):
                v = pt(tag, f"{ks}bigtoe") - pt(tag, f"{ks}heel"); nv = np.linalg.norm(v)
                if nv > 1e-6:
                    row[f"kin_kfoot_cos{s}_L"] = float(v @ XHAT / nv); row[f"kin_kfoot_sin{s}_F"] = float(v @ YHAT / nv)
                    row[f"kin_kfoot_goal{s}_L"] = _angle_lf(v, g, gl)
            if ok(tag, f"{ks}ank", f"{ps}ank"):
                d = (pt(tag, f"{ks}ank") - pt(tag, f"{ps}ank")) / h
                row[f"kin_stance_lat{s}_L"], row[f"kin_stance_fwd{s}_F"] = float(d @ l), float(d @ u)
                row[f"kin_kank_dy{s}_F"] = float(d[1])
            if ok(tag, f"{ks}knee", f"{ps}knee"):
                d = (pt(tag, f"{ks}knee") - pt(tag, f"{ps}knee")) / h
                row[f"kin_knee_lat{s}_L"], row[f"kin_knee_fwd{s}_F"] = float(d @ l), float(d @ u)

        for a, b in DELTA_PAIRS:
            d_ = dt(a, b)
            if a in ang_img and b in ang_img:
                for nm in ("sho", "hip"):
                    if nm in ang_img[a] and nm in ang_img[b]:
                        dang = _wrap(ang_img[b][nm] - ang_img[a][nm])
                        row[f"kin_d{nm}_img_{a}{b}_L"] = float(dang)
                        if np.isfinite(d_) and d_ > 1e-3:
                            row[f"kin_d{nm}_rate_{a}{b}_L"] = float(dang / d_)
                for nm in ("sho_w", "hip_w", "sho_hip_ratio"):
                    ka, kb_ = f"kin_{nm}_{a}_F", f"kin_{nm}_{b}_F"
                    if ka in row and kb_ in row:
                        row[f"kin_d{nm}_{a}{b}_F"] = row[kb_] - row[ka]
                ka, kb_ = f"kin_twist_{a}_L", f"kin_twist_{b}_L"
                if ka in row and kb_ in row:
                    row[f"kin_dtwist_{a}{b}_L"] = float(_wrap(row[kb_] - row[ka]))
            row[f"kin_dt_{a}{b}_F"] = float(d_)

        for a, b in VEL_PAIRS:
            d_ = dt(a, b)
            disp = {}
            for side in ("l", "r"):
                if ok(a, f"{side}ank") and ok(b, f"{side}ank"):
                    disp[side] = (pt(b, f"{side}ank") - pt(a, f"{side}ank")) / h
            for side, nm in ((ks, "kank"), (ps, "pank")):
                if side in disp:
                    v = disp[side]
                    row[f"kin_{nm}_d_lat_{a}{b}_L"], row[f"kin_{nm}_d_fwd_{a}{b}_F"] = float(v @ l), float(v @ u)
                    row[f"kin_{nm}_dlen_{a}{b}_F"] = float(np.linalg.norm(v))
                    if np.isfinite(d_) and d_ > 1e-3:
                        row[f"kin_{nm}_v_lat_{a}{b}_L"], row[f"kin_{nm}_v_fwd_{a}{b}_F"] = float(v @ l / d_), float(v @ u / d_)
                        row[f"kin_{nm}_vx_{a}{b}_L"], row[f"kin_{nm}_vy_{a}{b}_F"] = float(v[0] / d_), float(v[1] / d_)
                        row[f"kin_{nm}_speed_{a}{b}_F"] = float(np.linalg.norm(v) / d_)
            if "l" in disp and "r" in disp:
                dk, dp = np.linalg.norm(disp[ks]), np.linalg.norm(disp[ps])
                row[f"kin_kf_agree_{a}{b}_F"] = 1.0 if dk >= dp else 0.0
                row[f"kin_kf_ratio_{a}{b}_F"] = float((dk - dp) / (dk + dp + 1e-6))
            row[f"kin_dt_{a}{b}_F"] = float(d_)

        hips = [(tag, (pt(tag, "lhip") + pt(tag, "rhip")) / 2) for tag in SEQ if ok(tag, "lhip", "rhip")]
        if len(hips) >= 2:
            (ta, pa), (tb, pb) = hips[0], hips[-1]
            v = (pb - pa) / h; d_ = dt(ta, tb)
            if np.linalg.norm(v) > 1e-3:
                row["kin_hip_appr_L"] = _angle_lf(v, u, l)
            row["kin_hip_path_F"] = float(np.linalg.norm(v)); row["kin_hip_span_F"] = float(d_)
            if np.isfinite(d_) and d_ > 1e-3:
                row["kin_hip_v_lat_L"], row["kin_hip_v_fwd_F"] = float(v @ l / d_), float(v @ u / d_)
                row["kin_hip_speed_F"] = float(np.linalg.norm(v) / d_)
            if len(hips) >= 3:
                (tm, pm) = hips[len(hips) // 2]
                v1, v2 = (pm - pa) / h, (pb - pm) / h
                if np.linalg.norm(v1) > 1e-3 and np.linalg.norm(v2) > 1e-3:
                    a1, a2 = _angle_lf(v1, u, l), _angle_lf(v2, u, l)
                    row["kin_hip_appr_early_L"], row["kin_hip_appr_late_L"] = a1, a2
                    row["kin_hip_curve_L"] = float(_wrap(a2 - a1))
        for a in ("a23", "t16"):
            if ok("f0", f"{ps}ank") and ok(a, f"{ks}ank"):
                d = (pt("f0", f"{ps}ank") - pt(a, f"{ks}ank")) / h
                row[f"kin_step_lat_{a}_L"], row[f"kin_step_fwd_{a}_F"] = float(d @ l), float(d @ u)
                row[f"kin_step_len_{a}_F"] = float(np.linalg.norm(d))
        if ft is not None:
            path = []
            for tag in FAR:
                if (clip, tag) in ft.index:
                    b = ft.loc[(clip, tag)]
                    gp = _warp(np.array([[(b["x1"] + b["x2"]) / 2, b["y2"]]]), _h_of(cam, tag))[0]
                    path.append((tag, gp, float(ts.get((clip, tag), np.nan))))
            if "f0" in K and ok("f0", "lank", "rank"):
                path.append(("f0", (pt("f0", "lank") + pt("f0", "rank")) / 2, T["f0"]))
            elif (clip, "f0", "kicker") in bx.index:
                b = bx.loc[(clip, "f0", "kicker")]
                if np.isfinite(b["y2"]):
                    path.append(("f0", np.array([(b["x1"] + b["x2"]) / 2, b["y2"]]), float(ts.get((clip, "f0"), np.nan))))
            if len(path) >= 2:
                (ta, pa, t0), (tb, pb, t1) = path[0], path[-1]
                v = (pb - pa) / h; span = t1 - t0
                row["kin_run_span_F"] = float(span); row["kin_run_len_F"] = float(np.linalg.norm(v))
                row["kin_run_from_F"] = float(FAR.index(ta)) if ta in FAR else 5.0
                if np.linalg.norm(v) > 1e-3:
                    row["kin_run_appr_L"] = _angle_lf(v, u, l)
                if np.isfinite(span) and span > 1e-3:
                    row["kin_run_speed_F"] = float(np.linalg.norm(v) / span)
                    row["kin_run_v_lat_L"] = float(v @ l / span)
                late = [p for p in path if p[0] in ("t40", "t24", "a23", "f0")]
                if len(late) >= 2 and np.linalg.norm(late[-1][1] - late[0][1]) > 1e-3:
                    row["kin_run_appr40_L"] = _angle_lf((late[-1][1] - late[0][1]) / h, u, l)
                    if "kin_run_appr_L" in row and len(path) > len(late):
                        early = path[: len(path) - len(late) + 1]
                        ve = early[-1][1] - early[0][1]
                        if np.linalg.norm(ve) > 1e-3:
                            row["kin_run_curve_L"] = float(_wrap(row["kin_run_appr40_L"] - _angle_lf(ve / h, u, l)))
        rows.append(row)
    return pd.DataFrame(rows)
