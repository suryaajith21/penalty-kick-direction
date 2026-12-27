from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SCALE = {"kicker": 2.6, "keeper": 2.8}

def crop_square(img: np.ndarray, box, side: float, out: int, angle_deg: float = 0.0) -> np.ndarray:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    s = out / side
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, s)
    M[:, 2] += np.array([out / 2 - cx, out / 2 - cy])
    return cv2.warpAffine(img, M, (out, out), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)

def forward_angle(kicker_box, keeper_box) -> float:
    kx, ky = (kicker_box[0] + kicker_box[2]) / 2, kicker_box[3]
    gx, gy = (keeper_box[0] + keeper_box[2]) / 2, keeper_box[3]
    ang = np.degrees(np.arctan2(gy - ky, gx - kx))
    return float((-(ang + 90.0) + 180.0) % 360.0 - 180.0)

def make_crops(tracks: pd.DataFrame, frames: pd.DataFrame, frames_root, out_dir, out=768, canonical=False) -> pd.DataFrame:
    out_dir = Path(out_dir)
    fr = frames.set_index(["clip", "tag"])["image"]
    rows = []
    for (clip, tag), g in tracks[tracks["tracked"]].groupby(["clip", "tag"], sort=False):
        img = cv2.imread(str(Path(frames_root) / fr.loc[(clip, tag)]))
        boxes = {r.role: np.array([r.x1, r.y1, r.x2, r.y2], float) for r in g.itertuples()}
        ang = forward_angle(boxes["kicker"], boxes["keeper"]) if canonical and {"kicker", "keeper"} <= boxes.keys() else 0.0
        for role, box in boxes.items():
            side = SCALE[role] * max(box[3] - box[1], 8.0)
            crop = crop_square(img, box, side, out, ang)
            d = out_dir / role
            d.mkdir(parents=True, exist_ok=True)
            fn = d / f"{Path(clip).stem}_{tag}.jpg"
            cv2.imwrite(str(fn), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({"clip": clip, "tag": tag, "role": role, "crop": str(fn.relative_to(out_dir)), "side": side, "out": out,
                         "cx": (box[0] + box[2]) / 2, "cy": (box[1] + box[3]) / 2, "angle": ang,
                         "box_h": box[3] - box[1], "box_w": box[2] - box[0]})
    return pd.DataFrame(rows)

def crop_to_image(points_xy: np.ndarray, row) -> np.ndarray:
    s = row["out"] / row["side"]
    M = cv2.getRotationMatrix2D((row["cx"], row["cy"]), row["angle"], s)
    M[:, 2] += np.array([row["out"] / 2 - row["cx"], row["out"] / 2 - row["cy"]])
    Mi = cv2.invertAffineTransform(M)
    p = np.asarray(points_xy, np.float64)
    return p @ Mi[:, :2].T + Mi[:, 2]
