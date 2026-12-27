from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .detect import PERSON

TAGS_ORDER = ["t100", "t60", "t40", "a23", "t24", "t16", "t12", "t08", "f2", "f1", "f0", "click"]

def _mask_people(shape, boxes: np.ndarray, pad: float = 0.3) -> np.ndarray:
    mask = np.full(shape, 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
        m = pad * (y2 - y1)
        mask[int(max(y1 - m, 0)):int(y2 + m), int(max(x1 - m, 0)):int(x2 + m)] = 0
    return mask

def homography_to_ref(ref_gray, ref_mask, img_gray, img_mask, sift, matcher, ratio=0.75, ransac_px=3.0):
    k1, d1 = sift.detectAndCompute(img_gray, img_mask)
    k2, d2 = sift.detectAndCompute(ref_gray, ref_mask)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return np.eye(3), 0
    good = []
    for pair in matcher.knnMatch(d1, d2, k=2):
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good.append(pair[0])
    if len(good) < 8:
        return np.eye(3), 0
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    if H is None:
        return np.eye(3), 0
    return H, int(inl.sum())

def camera_table(frames: pd.DataFrame, det: pd.DataFrame, frames_root, clips=None, min_conf=0.3) -> pd.DataFrame:
    sift = cv2.SIFT_create(nfeatures=2000)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    dd = det[(det["model"] == "det") & (det["cls"] == PERSON) & (det["conf"] >= min_conf)]
    boxes_by = {k: g[["x1", "y1", "x2", "y2"]].to_numpy() for k, g in dd.groupby(["clip", "tag"], sort=False)}
    rows = []
    fr = frames if clips is None else frames[frames["clip"].isin(clips)]
    for clip, g in fr.groupby("clip", sort=False):
        g = g.set_index("tag")
        if "f0" not in g.index:
            continue
        ref = cv2.imread(str(Path(frames_root) / g.loc["f0", "image"]), cv2.IMREAD_GRAYSCALE)
        ref_mask = _mask_people(ref.shape, boxes_by.get((clip, "f0"), np.zeros((0, 4))))
        cx, cy = ref.shape[1] / 2, ref.shape[0] / 2
        for tag in g.index:
            if tag == "f0":
                H, inl = np.eye(3), -1
            else:
                img = cv2.imread(str(Path(frames_root) / g.loc[tag, "image"]), cv2.IMREAD_GRAYSCALE)
                H, inl = homography_to_ref(ref, ref_mask, img, _mask_people(img.shape, boxes_by.get((clip, tag), np.zeros((0, 4)))), sift, matcher)
            p = cv2.perspectiveTransform(np.float32([[[cx, cy]]]), H)[0, 0]
            rows.append({"clip": clip, "tag": tag, "inliers": inl, "pan_dx": float(p[0] - cx), "pan_dy": float(p[1] - cy),
                         **{f"h{i}{j}": float(H[i, j]) for i in range(3) for j in range(3)}})
    return pd.DataFrame(rows)

def to_ref(points_xy: np.ndarray, row) -> np.ndarray:
    H = np.array([[row[f"h{i}{j}"] for j in range(3)] for i in range(3)], np.float64)
    return cv2.perspectiveTransform(np.asarray(points_xy, np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)
