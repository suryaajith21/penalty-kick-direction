from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .crops import SCALE, crop_to_image

HALPE26_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
               "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip")
HALPE26_NAMES = ["nose", "leye", "reye", "lear", "rear", "lsho", "rsho", "lelb", "relb", "lwri", "rwri", "lhip", "rhip",
                 "lknee", "rknee", "lank", "rank", "head", "neck", "hip", "lbigtoe", "rbigtoe", "lsmalltoe", "rsmalltoe",
                 "lheel", "rheel"]
HALPE26_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 17, 18, 19, 21, 20, 23, 22, 25, 24]
KP = len(HALPE26_NAMES)
COLS = [f"{n}_{a}" for n in HALPE26_NAMES for a in "xyc"]

def load_model(device: str = "cpu"):
    from rtmlib import RTMPose
    return RTMPose(HALPE26_URL, model_input_size=(288, 384), backend="onnxruntime", device=device)

def crop_bbox(row) -> list[float]:
    s = row["out"] / row["side"]
    bw, bh = row["box_w"] * s, row["box_h"] * s
    c = row["out"] / 2
    return [c - bw / 2, c - bh / 2, c + bw / 2, c + bh / 2]

def pose_crops(crops: pd.DataFrame, crops_root, model=None, tta: bool = True, device: str = "cpu") -> pd.DataFrame:
    model = model or load_model(device)
    rows = []
    for i, r in enumerate(crops.itertuples(index=False)):
        img = cv2.imread(str(Path(crops_root) / r.crop))
        if img is None:
            continue
        rd = r._asdict()
        bbox = crop_bbox(rd)
        k, s = model(img, bboxes=[bbox])
        k, s = k[0], s[0]
        if tta:
            W = img.shape[1]
            kf, sf = model(img[:, ::-1].copy(), bboxes=[[W - bbox[2], bbox[1], W - bbox[0], bbox[3]]])
            kf, sf = kf[0][HALPE26_FLIP], sf[0][HALPE26_FLIP]
            kf[:, 0] = W - kf[:, 0]
            w1, w2 = s / np.maximum(s + sf, 1e-6), sf / np.maximum(s + sf, 1e-6)
            k = k * w1[:, None] + kf * w2[:, None]
            s = (s + sf) / 2
        full = crop_to_image(k, rd)
        row = {"clip": r.clip, "tag": r.tag, "role": r.role, "crop": r.crop}
        row.update({f"{n}_x": full[j, 0] for j, n in enumerate(HALPE26_NAMES)})
        row.update({f"{n}_y": full[j, 1] for j, n in enumerate(HALPE26_NAMES)})
        row.update({f"{n}_c": float(s[j]) for j, n in enumerate(HALPE26_NAMES)})
        rows.append(row)
        if (i + 1) % 500 == 0:
            print(f"pose {i + 1}/{len(crops)}", flush=True)
    return pd.DataFrame(rows)
