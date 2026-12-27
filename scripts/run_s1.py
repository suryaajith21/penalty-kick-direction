import argparse

import _common
from pk.detect import run_detection
from pk.video import load_frames_table

ap = argparse.ArgumentParser()
ap.add_argument("--frames", default="artifacts/s0")
ap.add_argument("--out", default="artifacts/s1")
ap.add_argument("--det", default="yolo11x.pt")
ap.add_argument("--pose", default="yolo11x-pose.pt")
ap.add_argument("--imgsz", type=int, default=1280)
ap.add_argument("--conf", type=float, default=0.10)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--device", default=None)
ap.add_argument("--tags", default=None, help="comma list; default all sampled tags")
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
frames = load_frames_table(a.frames)
if a.limit:
    frames = frames[frames['clip'].isin(frames['clip'].drop_duplicates().head(a.limit))]
det = run_detection(frames, a.frames, a.out, a.det or None, a.pose or None, a.imgsz, a.conf, a.batch, a.device,
                    tags=a.tags.split(",") if a.tags else None)
print(len(det), "detections;", det.groupby(["model", "cls"]).size().to_dict())
