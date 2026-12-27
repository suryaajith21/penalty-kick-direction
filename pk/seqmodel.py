from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data import GK, GOAL, KICK, encode
from .features import kicker_axes
from .pose_hq import HALPE26_FLIP, HALPE26_NAMES

TAGS = ["a23", "t16", "t12", "t08", "f2", "f1", "f0"]
ROLES_ = ["kicker", "keeper"]
KP = len(HALPE26_NAMES)
FLIP_KICK = np.array([2, 1, 0]); FLIP_GK = np.array([2, 1, 0])

def build_tensors(P: pd.DataFrame, tracks: pd.DataFrame, clips: list[str], roles=tuple(ROLES_)) -> tuple[np.ndarray, np.ndarray]:
    T = len(TAGS)
    X = np.zeros((len(clips), T * 2, KP * 3 + 5), np.float32)
    M = np.zeros((len(clips), T * 2), bool)
    bx = tracks.set_index(["clip", "tag", "role"])
    pi = P.set_index(["clip", "tag", "role"])
    xcols = [f"{n}_x" for n in HALPE26_NAMES]; ycols = [f"{n}_y" for n in HALPE26_NAMES]; ccols = [f"{n}_c" for n in HALPE26_NAMES]
    for i, clip in enumerate(clips):
        try:
            kb = bx.loc[(clip, "a23", "kicker")][["x1", "y1", "x2", "y2"]].to_numpy(float)
            gb = bx.loc[(clip, "a23", "keeper")][["x1", "y1", "x2", "y2"]].to_numpy(float)
        except KeyError:
            continue
        u, l, dist = kicker_axes(kb, gb)
        R = np.stack([l, u], 0)
        ref = {}
        try:
            k0 = pi.loc[(clip, "a23", "kicker")]
            if isinstance(k0, pd.DataFrame):
                k0 = k0.iloc[0]
            hip0 = np.array([(k0["lhip_x"] + k0["rhip_x"]) / 2, (k0["lhip_y"] + k0["rhip_y"]) / 2])
            ank0 = np.array([(k0["lank_x"] + k0["rank_x"]) / 2, (k0["lank_y"] + k0["rank_y"]) / 2])
            scale0 = max(np.linalg.norm(hip0 - ank0), 8.0)
            ref["kicker"] = hip0; ref["keeper"] = np.array([(gb[0] + gb[2]) / 2, gb[3]])
        except KeyError:
            scale0 = None
        for t, tag in enumerate(TAGS):
            try:
                k = pi.loc[(clip, tag, "kicker")]
                if isinstance(k, pd.DataFrame):
                    k = k.iloc[0]
                hip = np.array([(k["lhip_x"] + k["rhip_x"]) / 2, (k["lhip_y"] + k["rhip_y"]) / 2])
                ank = np.array([(k["lank_x"] + k["rank_x"]) / 2, (k["lank_y"] + k["rank_y"]) / 2])
                scale = max(np.linalg.norm(hip - ank), 8.0)
            except KeyError:
                continue
            for r, role in enumerate(ROLES_):
                if role not in roles:
                    continue
                try:
                    p = pi.loc[(clip, tag, role)]
                    if isinstance(p, pd.DataFrame):
                        p = p.iloc[0]
                except KeyError:
                    continue
                xy = np.stack([p[xcols].to_numpy(float), p[ycols].to_numpy(float)], 1)
                rel = (xy - hip) @ R.T / scale
                conf = p[ccols].to_numpy(float)
                try:
                    b = bx.loc[(clip, tag, role)][["x1", "y1", "x2", "y2"]].to_numpy(float)
                    cen = np.array([(b[0] + b[2]) / 2, b[3]])
                    off = (cen - hip) @ R.T / scale
                    bh = (b[3] - b[1]) / scale
                except KeyError:
                    off, bh = np.zeros(2), 0.0; cen = hip
                tok = t * 2 + r
                X[i, tok, :KP] = rel[:, 0]; X[i, tok, KP:2 * KP] = rel[:, 1]; X[i, tok, 2 * KP:3 * KP] = conf
                X[i, tok, 3 * KP:3 * KP + 3] = [off[0], off[1], bh]
                if scale0 is not None:
                    pos = hip if role == "kicker" else cen
                    X[i, tok, 3 * KP + 3:] = (pos - ref[role]) @ R.T / scale0
                M[i, tok] = True
    return X, M

def mirror(X: np.ndarray) -> np.ndarray:
    Xm = X.copy()
    Xm[:, :, :KP] = -X[:, :, :KP][:, :, HALPE26_FLIP]
    Xm[:, :, KP:2 * KP] = X[:, :, KP:2 * KP][:, :, HALPE26_FLIP]
    Xm[:, :, 2 * KP:3 * KP] = X[:, :, 2 * KP:3 * KP][:, :, HALPE26_FLIP]
    Xm[:, :, 3 * KP] = -X[:, :, 3 * KP]
    Xm[:, :, 3 * KP + 3] = -X[:, :, 3 * KP + 3]
    return Xm

class PoseTransformer(nn.Module):
    def __init__(self, d_in, d=96, heads=4, layers=2, n_tok=len(TAGS) * 2, p=0.3, n_meta=2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(p))
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d))
        enc = nn.TransformerEncoderLayer(d, heads, d * 2, dropout=p, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.meta = nn.Linear(n_meta, d)
        self.heads = nn.ModuleDict({"kick": nn.Linear(d, 3), "gk": nn.Linear(d, 3), "goal": nn.Linear(d, 2)})
        self.drop = nn.Dropout(p)

    def forward(self, x, m, meta):
        h = self.inp(x) + self.pos
        h = self.enc(h, src_key_padding_mask=~m)
        h = h.masked_fill(~m[..., None], 0).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        h = self.drop(h + self.meta(meta))
        return {k: head(h) for k, head in self.heads.items()}

def oof_transformer(P, tracks, labels: pd.DataFrame, folds: pd.DataFrame, seeds=(0, 1, 2), epochs=60, lr=1e-3,
                    device=None, verbose=True, roles=tuple(ROLES_), canon=False) -> dict[str, pd.DataFrame]:
    device = device or "cpu"
    df = labels[["clip", "split", "preferred_foot", "gender", "kick_direction", "goalkeeper_direction", "goal_outcome"]].merge(folds[["clip", "fold"]], on="clip")
    clips = df["clip"].tolist()
    X, M = build_tensors(P, tracks, clips, roles=roles)
    Xm = mirror(X)
    meta = np.stack([(df["preferred_foot"] == "right").astype(float), (df["gender"] == "M").astype(float)], 1).astype(np.float32)
    meta_m = meta.copy(); meta_m[:, 0] = 1 - meta_m[:, 0]
    pub = df["split"].eq("public").to_numpy()
    yk = np.where(pub, encode(df["kick_direction"].fillna("left"), KICK), -1)
    yg = np.where(pub, encode(df["goalkeeper_direction"].fillna("left"), GK), -1)
    yo = np.where(pub, encode(df["goal_outcome"].fillna("goal"), GOAL), -1)
    f = df["fold"].fillna(-1).astype(int).to_numpy()
    left = (df["preferred_foot"] != "right").to_numpy()
    if canon:
        X = np.where(left.reshape((-1,) + (1,) * (X.ndim - 1)), Xm, X); meta = np.where(left[:, None], meta_m, meta).astype(np.float32)
        yk = np.where(left & pub, FLIP_KICK[np.maximum(yk, 0)], yk); yg = np.where(left & pub, FLIP_GK[np.maximum(yg, 0)], yg)
    out = {"kick_direction": np.zeros((len(df), 3)), "goalkeeper_direction": np.zeros((len(df), 3)), "goal_outcome": np.zeros((len(df), 2))}
    nmod = np.zeros(len(df))
    for k in sorted(set(f[pub])):
        tr = pub & (f != k); te = (f == k) | ~pub
        if canon:
            Xtr, Mtr, mtr = X[tr], M[tr], meta[tr]; ytr = {"kick": yk[tr], "gk": yg[tr], "goal": yo[tr]}
        else:
            Xtr = np.concatenate([X[tr], Xm[tr]]); Mtr = np.concatenate([M[tr], M[tr]]); mtr = np.concatenate([meta[tr], meta_m[tr]])
            ytr = {"kick": np.concatenate([yk[tr], FLIP_KICK[yk[tr]]]), "gk": np.concatenate([yg[tr], FLIP_GK[yg[tr]]]), "goal": np.concatenate([yo[tr], yo[tr]])}
        for s in seeds:
            torch.manual_seed(s); np.random.seed(s)
            model = PoseTransformer(X.shape[-1]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(Xtr) / 64)))
            ce = nn.CrossEntropyLoss(label_smoothing=0.1)
            Xt, Mt, mt = torch.tensor(Xtr).to(device), torch.tensor(Mtr).to(device), torch.tensor(mtr).to(device)
            Yt = {n: torch.tensor(v).to(device) for n, v in ytr.items()}
            n = len(Xt)
            for ep in range(epochs):
                model.train()
                perm = torch.randperm(n, device=device)
                for b in range(0, n, 64):
                    idx = perm[b:b + 64]
                    xb = Xt[idx] + 0.02 * torch.randn_like(Xt[idx]) * Mt[idx][..., None]
                    o = model(xb, Mt[idx], mt[idx])
                    loss = ce(o["kick"], Yt["kick"][idx]) + 0.5 * ce(o["gk"], Yt["gk"][idx]) + 0.3 * ce(o["goal"], Yt["goal"][idx])
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            model.eval()
            with torch.no_grad():
                def pred(Xa, Ma, ma):
                    o = model(torch.tensor(Xa).to(device), torch.tensor(Ma).to(device), torch.tensor(ma).to(device))
                    return {n: torch.softmax(v, 1).cpu().numpy() for n, v in o.items()}
                p = pred(X[te], M[te], meta[te])
                if canon:
                    lt = left[te]; p["kick"][lt] = p["kick"][lt][:, FLIP_KICK]; p["gk"][lt] = p["gk"][lt][:, FLIP_GK]
                    pm = {n: v.copy() for n, v in p.items()}; pm["kick"] = pm["kick"][:, FLIP_KICK]; pm["gk"] = pm["gk"][:, FLIP_GK]
                else:
                    pm = pred(Xm[te], M[te], meta_m[te])
                out["kick_direction"][te] += (p["kick"] + pm["kick"][:, FLIP_KICK]) / 2
                out["goalkeeper_direction"][te] += (p["gk"] + pm["gk"][:, FLIP_GK]) / 2
                out["goal_outcome"][te] += (p["goal"] + pm["goal"]) / 2
            nmod[te] += 1
        if verbose:
            pk = out["kick_direction"][f == k] / nmod[f == k][:, None]
            print(f"fold {k}: kick acc {np.mean(pk.argmax(1) == yk[f == k]):.3f}", flush=True)
    res = {}
    for t, C in (("kick_direction", 3), ("goalkeeper_direction", 3), ("goal_outcome", 2)):
        pr = out[t] / np.maximum(nmod, 1)[:, None]
        res[t] = df[["clip", "split", "fold"]].assign(y=df[t], **{f"p{i}": pr[:, i] for i in range(C)})
    return res
