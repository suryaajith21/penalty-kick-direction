from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import TARGETS, find_root, template

COLS = ["clip", "kick_direction", "goalkeeper_direction", "goal_outcome"]

def validate_submission(path, root=None) -> pd.DataFrame:
    tmpl = template(root)
    sub = pd.read_csv(path)
    assert list(sub.columns) == COLS, f"columns must be {COLS}, got {list(sub.columns)}"
    assert len(sub) == len(tmpl), f"expected {len(tmpl)} rows (template), got {len(sub)}"
    if len(tmpl) != 900:
        print(f"warning: template has {len(tmpl)} rows, the real competition has 900")
    assert sub["clip"].is_unique, "duplicate clips"
    assert set(sub["clip"]) == set(tmpl["clip"]), "clip set differs from submission_template.csv"
    for col, allowed in TARGETS.items():
        bad = set(sub[col].unique()) - set(allowed)
        assert not bad, f"{col} has invalid values {bad}"
    return sub

def write_submission(pred: pd.DataFrame, path, root=None) -> Path:
    tmpl = template(root)[["clip"]]
    out = tmpl.merge(pred[COLS], on="clip", how="left")
    missing = int(out["kick_direction"].isna().sum())
    assert missing == 0, f"{missing} private clips have no prediction"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out[COLS].to_csv(path, index=False)
    validate_submission(path, root)
    return path
