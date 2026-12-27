from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PERSON, BALL = 0, 32
KP_COLS = [f"kp{j}_{a}" for j in range(17) for a in "xyc"]
BOX_COLS = ["x1", "y1", "x2", "y2"]

def get_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def _predict(model, paths: list[str], imgsz: int, conf: float, device: str, batch: int, classes=None):
    kw = dict(imgsz=imgsz, conf=conf, device=device, verbose=False, max_det=30)
    if classes is not None:
        kw["classes"] = classes
    if device == "mps":
        return [model.predict(p, **kw)[0] for p in paths]
    if device == "0":
        try:
            model.predict(paths[:1], quantize=16, **kw)
            kw["quantize"] = 16
        except TypeError:
            kw["half"] = True
        except Exception:
            pass
    out = []
    for i in range(0, len(paths), batch):
        out += list(model.predict(paths[i:i + batch], **kw))
    return out

def results_to_rows(results, keys: list[tuple[str, str]], model_name: str) -> list[dict]:
    rows = []
    for (clip, tag), r in zip(keys, results):
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        kp = r.keypoints.data.cpu().numpy() if getattr(r, "keypoints", None) is not None else None
        h, w = r.orig_shape
        for i in range(len(conf)):
            row = {"clip": clip, "tag": tag, "model": model_name, "cls": int(cls[i]), "conf": float(conf[i]),
                   "x1": float(xyxy[i, 0]), "y1": float(xyxy[i, 1]), "x2": float(xyxy[i, 2]), "y2": float(xyxy[i, 3]),
                   "img_w": int(w), "img_h": int(h)}
            if kp is not None and i < len(kp):
                row.update(dict(zip(KP_COLS, kp[i].reshape(-1).astype(float))))
            rows.append(row)
    return rows

def run_detection(frames: pd.DataFrame, frames_root, out_dir, det_weights="yolo11x.pt", pose_weights="yolo11x-pose.pt",
                  imgsz=1280, conf=0.10, batch=16, device=None, chunk_clips=100, tags=None) -> pd.DataFrame:
    from ultralytics import YOLO
    device = device or get_device()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if tags is not None:
        frames = frames[frames["tag"].isin(tags)]
    frames = frames.drop_duplicates(["clip", "tag"]).sort_values(["clip", "tag"]).reset_index(drop=True)
    clips = frames["clip"].drop_duplicates().tolist()
    det = YOLO(det_weights) if det_weights else None
    pose = YOLO(pose_weights) if pose_weights else None
    print(f"device={device} clips={len(clips)} frames={len(frames)} imgsz={imgsz}", flush=True)
    for c0 in range(0, len(clips), chunk_clips):
        part = out_dir / f"det_part{c0 // chunk_clips:03d}.parquet"
        if part.exists():
            continue
        sub = frames[frames["clip"].isin(clips[c0:c0 + chunk_clips])]
        paths = [str(Path(frames_root) / p) for p in sub["image"]]
        keys = list(zip(sub["clip"], sub["tag"]))
        rows = []
        if det is not None:
            rows += results_to_rows(_predict(det, paths, imgsz, conf, device, batch, classes=[PERSON, BALL]), keys, "det")
        if pose is not None:
            rows += results_to_rows(_predict(pose, paths, imgsz, conf, device, batch), keys, "pose")
        pd.DataFrame(rows).to_parquet(part, index=False)
        print(f"detection {min(c0 + chunk_clips, len(clips))}/{len(clips)} clips", flush=True)
    return load_detections(out_dir)

def load_detections(out_dir) -> pd.DataFrame:
    parts = sorted(Path(out_dir).glob("det_part*.parquet"))
    if not parts:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)

def people(det: pd.DataFrame) -> pd.DataFrame:
    return det[(det["model"] == "pose") & (det["cls"] == PERSON)]

def balls(det: pd.DataFrame) -> pd.DataFrame:
    return det[(det["model"] == "det") & (det["cls"] == BALL)]
