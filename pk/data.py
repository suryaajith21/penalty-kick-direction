from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

KICK = ["left", "middle", "right"]
GK = ["left", "stands in the middle", "right"]
GOAL = ["goal", "no_goal"]
TARGETS = {"kick_direction": KICK, "goalkeeper_direction": GK, "goal_outcome": GOAL}
WEIGHTS = {"kick_direction": 0.70, "goalkeeper_direction": 0.30, "goal_outcome": 0.0}
FLIP = {"left": "right", "right": "left"}

CANDIDATE_ROOTS = [
    os.environ.get("PK_DATA", ""),
    str(Path(__file__).resolve().parents[1] / "data"),
    "data",
]

def _first(root: Path, *names: str) -> Path:
    for n in names:
        hits = sorted(root.rglob(n))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"none of {names} under {root}")

def find_root(root: str | os.PathLike | None = None) -> Path:
    for cand in ([root] if root else []) + CANDIDATE_ROOTS:
        if not cand:
            continue
        p = Path(cand).expanduser()
        if not p.exists():
            continue
        try:
            _first(p, "public_ground_truth.csv", "train_ground_truth.csv")
            return p
        except FileNotFoundError:
            continue
    raise FileNotFoundError("competition data not found; set PK_DATA or pass root=")

def clip_index(root: Path) -> dict[str, str]:
    return {p.name: str(p) for p in root.rglob("*.mp4")}

def load_meta(root=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = find_root(root)
    pub = pd.read_csv(_first(root, "public_ground_truth.csv", "train_ground_truth.csv"))
    pub["split"] = "public"
    prv = pd.read_csv(_first(root, "private_metadata.csv"))
    prv["split"] = "private"
    meta = pd.concat([pub, prv], ignore_index=True)
    idx = clip_index(root)
    meta["path"] = meta["clip"].map(idx)
    missing = int(meta["path"].isna().sum())
    if missing:
        print(f"note: {missing} of {len(meta)} clips have no mp4 under {root} (only the inventory stage needs them)")
    meta["width"] = meta["resolution"].str.split("x").str[0].astype(int)
    meta["height"] = meta["resolution"].str.split("x").str[1].astype(int)
    clicks = pd.read_csv(_first(root, "public_position_clicks.csv"))
    return meta, clicks

def template(root=None) -> pd.DataFrame:
    return pd.read_csv(_first(find_root(root), "submission_template.csv"))

def make_folds(meta: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    out = meta[["clip", "split", "source_id"]].copy()
    out["fold"] = -1
    pub = out["split"] == "public"
    y = meta.loc[pub, "kick_direction"].to_numpy()
    g = meta.loc[pub, "source_id"].to_numpy()
    n_splits = max(2, min(n_splits, len(set(g)), int(pd.Series(y).value_counts().min())))
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(pub.sum(), -1)
    for k, (_, va) in enumerate(skf.split(np.zeros(len(y)), y, g)):
        fold[va] = k
    out.loc[pub, "fold"] = fold
    return out

def flip_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("kick_direction", "goalkeeper_direction", "preferred_foot"):
        if col in out:
            out[col] = out[col].map(lambda s: FLIP.get(s, s))
    return out

def score(truth: pd.DataFrame, pred: pd.DataFrame) -> dict:
    m = truth.merge(pred, on="clip", suffixes=("", "_pred"))
    assert len(m) == len(truth), "prediction is missing clips"
    res = {}
    total = 0.0
    for t, w in WEIGHTS.items():
        acc = float((m[t] == m[f"{t}_pred"]).mean())
        res[t] = acc
        total += w * acc
    res["score"] = total
    return res

def prior_predictions(meta: pd.DataFrame) -> pd.DataFrame:
    out = meta[["clip"]].copy()
    out["kick_direction"] = np.where(meta["preferred_foot"].eq("left"), "right", "left")
    out["goalkeeper_direction"] = "left"
    out["goal_outcome"] = "goal"
    return out

def encode(series: pd.Series, classes: list[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(classes)}
    return series.map(idx).to_numpy()

def decode(codes: np.ndarray, classes: list[str]) -> np.ndarray:
    return np.asarray(classes, dtype=object)[np.asarray(codes)]
