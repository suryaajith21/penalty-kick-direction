from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

OFFSETS = {"f0": 0.0, "f1": "1f", "f2": "2f", "t08": 0.08, "t12": 0.12, "t16": 0.16,
           "t24": 0.24, "t40": 0.40, "t60": 0.60, "t100": 1.00}
ANCHOR_TAG, ANCHOR_S = "a23", 0.23
CLICK_TAG = "click"
JPEG_Q = 95

def clip_stem(clip: str) -> str:
    return Path(clip).stem

def count_frames(path: str) -> tuple[int, float, float, int, int]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n, last_ms = 0, 0.0
    while cap.grab():
        n += 1
        last_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
    cap.release()
    return n, fps, last_ms, w, h

def plan_frames(n: int, fps: float, click_time: float | None = None) -> list[dict]:
    t_end = (n - 1) / fps
    plan = []
    for tag, off in list(OFFSETS.items()) + [(ANCHOR_TAG, ANCHOR_S)]:
        sec = (int(off[0]) / fps) if isinstance(off, str) else float(off)
        idx = int(round((t_end - sec) * fps))
        padded = idx < 0
        idx = max(idx, 0)
        plan.append({"tag": tag, "offset_s": sec, "frame_idx": idx, "t_s": idx / fps, "padded": padded})
    if click_time is not None and np.isfinite(click_time):
        idx = int(np.clip(round(click_time * fps), 0, n - 1))
        plan.append({"tag": CLICK_TAG, "offset_s": t_end - idx / fps, "frame_idx": idx, "t_s": idx / fps, "padded": False})
    return plan

def inventory_clip(path: str, clip: str, split: str, out_dir: str, click_time: float | None = None) -> list[dict]:
    n, fps, last_ms, w, h = count_frames(path)
    if n == 0:
        raise RuntimeError(f"no frames decoded from {path}")
    plan = plan_frames(n, fps, click_time)
    wanted = {p["frame_idx"] for p in plan}
    frames_dir = Path(out_dir) / "frames" / clip_stem(clip)
    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(path)
    got = {}
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            got[i] = frame
        i += 1
    cap.release()
    t_end = (n - 1) / fps
    vfr = abs(last_ms / 1000.0 - t_end) > 1.5 / fps if last_ms > 0 else False
    rows = []
    for p in plan:
        img = got.get(p["frame_idx"])
        if img is None:
            k = min(got, key=lambda j: abs(j - p["frame_idx"]))
            img = got[k]
        fn = frames_dir / f"{p['tag']}.jpg"
        cv2.imwrite(str(fn), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        rows.append({"clip": clip, "split": split, "tag": p["tag"], "offset_s": p["offset_s"],
                     "frame_idx": p["frame_idx"], "t_s": p["t_s"], "padded": p["padded"],
                     "n_frames": n, "fps": fps, "t_end": t_end, "width": w, "height": h,
                     "vfr_suspect": vfr, "image": str(fn.relative_to(out_dir))})
    return rows

def _job(args):
    try:
        return inventory_clip(*args), None
    except Exception as e:
        return [], f"{args[1]}: {e!r}"

def run_inventory(meta: pd.DataFrame, clicks: pd.DataFrame | None, out_dir: str, workers: int | None = None,
                  limit: int | None = None) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    click_t = {}
    if clicks is not None:
        click_t = dict(zip(clicks["clip"], clicks["kicker_click_time_seconds"]))
    rows_meta = meta[meta["path"].notna()]
    rows_meta = rows_meta if limit is None else rows_meta.head(limit)
    jobs = [(r.path, r.clip, r.split, str(out_dir), click_t.get(r.clip)) for r in rows_meta.itertuples()]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    rows, errors = [], []
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            r, err = f.result()
            rows.extend(r)
            if err:
                errors.append(err)
            if k % 100 == 0 or k == len(futs):
                print(f"inventory {k}/{len(futs)} clips, {len(errors)} errors", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "frames.parquet", index=False)
    if errors:
        (out_dir / "inventory_errors.txt").write_text("\n".join(errors))
        print("ERRORS:", *errors[:10], sep="\n")
    return df

def load_frames_table(out_dir) -> pd.DataFrame:
    return pd.read_parquet(Path(out_dir) / "frames.parquet")

def read_image(out_dir, rel_path: str) -> np.ndarray:
    return cv2.imread(str(Path(out_dir) / rel_path))
