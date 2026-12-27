from __future__ import annotations

import numpy as np
import pandas as pd

from .data import GK, GOAL, KICK, WEIGHTS, encode
from .features import mirror_features

FLIP_KICK = np.array([2, 1, 0])
FLIP_GK = np.array([2, 1, 0])

def _lgbm(n_classes, seed, **kw):
    import lightgbm as lgb
    params = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=25, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, random_state=seed, verbose=-1)
    params.update(kw)
    return lgb.LGBMClassifier(objective="multiclass" if n_classes > 2 else "binary", **params)

def oof_gbdt(F: pd.DataFrame, labels: pd.DataFrame, folds: pd.DataFrame, feats: list[str], target: str,
             mirror: bool = True, seeds=(0, 1, 2), extra_cols: list[str] = (), canon: bool = False,
             pseudo: pd.DataFrame | None = None, pseudo_min: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    classes = {"kick_direction": KICK, "goalkeeper_direction": GK, "goal_outcome": GOAL}[target]
    flip_idx = {"kick_direction": FLIP_KICK, "goalkeeper_direction": FLIP_GK, "goal_outcome": np.arange(2)}[target]
    df = F.merge(labels[["clip", "split", "source_id", "preferred_foot", "gender", target]].rename(columns={target: "y"}), on="clip", how="inner")
    df = df.merge(folds[["clip", "fold"]], on="clip", how="left")
    df["pf"] = (df["preferred_foot"] == "right").astype(float)
    df["male"] = (df["gender"] == "M").astype(float)
    cols = list(feats) + ["pf", "male"] + list(extra_cols)
    pub = df["split"].eq("public").to_numpy()
    y = np.where(pub, encode(df["y"].fillna(classes[0]), classes), -1)
    X = df[cols].to_numpy(float)
    Xm = mirror_features(df[cols]).assign(pf=1 - df["pf"]).to_numpy(float)
    ym = np.where(y >= 0, flip_idx[np.maximum(y, 0)], -1)
    C = len(classes)
    if canon:
        left = df["pf"].to_numpy() == 0
        X = np.where(left[:, None], Xm, X); y = np.where(left, ym, y); mirror = False
    oof = np.zeros((len(df), C))
    n_models = np.zeros(len(df))
    f = df["fold"].fillna(-1).astype(int).to_numpy()
    for k in sorted(set(f[pub])):
        tr = pub & (f != k)
        te = (f == k) | ~pub
        yk, ymk = y, ym
        if pseudo is not None:
            ps = pseudo[(pseudo["fold"] == k) & (pseudo["conf"] >= pseudo_min)]
            pl = df["clip"].map(dict(zip(ps["clip"], ps["label"])))
            pmask = (~pub) & pl.notna().to_numpy()
            yp = np.full(len(df), -1); yp[pmask] = encode(pl[pmask], classes)
            ypm = np.where(yp >= 0, flip_idx[np.maximum(yp, 0)], -1)
            if canon:
                yp = np.where(left, ypm, yp)
            yk, ymk = np.where(pmask, yp, y), np.where(pmask, ypm, ym)
            tr = tr | pmask
        Xtr = np.vstack([X[tr], Xm[tr]]) if mirror else X[tr]
        ytr = np.concatenate([yk[tr], ymk[tr]]) if mirror else yk[tr]
        for s in seeds:
            m = _lgbm(C, s).fit(Xtr, ytr)
            p = m.predict_proba(X[te])
            if mirror:
                pm = m.predict_proba(Xm[te])[:, flip_idx]
                p = (p + pm) / 2
            if canon:
                lt = left[te]; p[lt] = p[lt][:, flip_idx]
            if C == 2 and p.shape[1] == 2:
                pass
            oof[te] += p
            n_models[te] += 1
    oof /= np.maximum(n_models, 1)[:, None]
    return df[["clip", "split", "fold", "y"]].assign(**{f"p{i}": oof[:, i] for i in range(C)})

def score_oof(res: pd.DataFrame, target: str) -> dict:
    classes = {"kick_direction": KICK, "goalkeeper_direction": GK, "goal_outcome": GOAL}[target]
    pub = res[res["split"] == "public"]
    P = pub[[f"p{i}" for i in range(len(classes))]].to_numpy()
    pred = np.asarray(classes)[P.argmax(1)]
    acc = float((pred == pub["y"]).mean())
    per_fold = pub.assign(ok=(pred == pub["y"])).groupby("fold")["ok"].mean().round(3).to_dict()
    return {"acc": round(acc, 4), "worst_fold": round(min(per_fold.values()), 4), "per_fold": per_fold}

def weighted_score(kick: dict, gk: dict, goal: dict) -> float:
    return WEIGHTS["kick_direction"] * kick["acc"] + WEIGHTS["goalkeeper_direction"] * gk["acc"] + WEIGHTS["goal_outcome"] * goal["acc"]

def stack(members: dict[str, pd.DataFrame], target: str, labels: pd.DataFrame, folds: pd.DataFrame, Cs=(0.03, 0.1, 0.3, 1.0)):
    from sklearn.linear_model import LogisticRegression
    classes = {"kick_direction": KICK, "goalkeeper_direction": GK, "goal_outcome": GOAL}[target]
    C = len(classes)
    base = next(iter(members.values()))[["clip", "split", "fold", "y"]].copy()
    cols = []
    for name, df in members.items():
        m = df.set_index("clip").loc[base["clip"]]
        for i in range(C):
            base[f"{name}_{i}"] = np.log(np.clip(m[f"p{i}"].to_numpy(), 1e-4, 1))
            cols.append(f"{name}_{i}")
    lab = labels.set_index("clip").loc[base["clip"]]
    base["pf"] = (lab["preferred_foot"].to_numpy() == "right").astype(float)
    base["male"] = (lab["gender"].to_numpy() == "M").astype(float)
    cols += ["pf", "male"]
    X = base[cols].to_numpy(float)
    pub = base["split"].eq("public").to_numpy()
    y = np.where(pub, encode(base["y"].fillna(classes[0]), classes), -1)
    f = base["fold"].fillna(-1).astype(int).to_numpy()
    best = None
    for Cval in Cs:
        oof = np.zeros((len(base), C)); n = np.zeros(len(base))
        for k in sorted(set(f[pub])):
            tr = pub & (f != k); te = (f == k) | ~pub
            lr = LogisticRegression(C=Cval, max_iter=2000).fit(X[tr], y[tr])
            p = np.zeros((te.sum(), C)); p[:, lr.classes_] = lr.predict_proba(X[te])
            oof[te] += p; n[te] += 1
        oof /= np.maximum(n, 1)[:, None]
        acc = float((oof[pub].argmax(1) == y[pub]).mean())
        if best is None or acc > best[0]:
            best = (acc, Cval, oof)
    acc, Cval, oof = best
    res = base[["clip", "split", "fold", "y"]].assign(**{f"p{i}": oof[:, i] for i in range(C)})
    return res, Cval

def predictions(res_by_target: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = None
    for t, classes in (("kick_direction", KICK), ("goalkeeper_direction", GK), ("goal_outcome", GOAL)):
        r = res_by_target[t]
        P = r[[f"p{i}" for i in range(len(classes))]].to_numpy()
        d = r[["clip"]].assign(**{t: np.asarray(classes)[P.argmax(1)]})
        out = d if out is None else out.merge(d, on="clip")
    return out
