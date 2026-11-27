"""
Saving / loading per-frame detections.

File format: results/detections/<method>/<clip_id>.csv
    frame,x,y,r,conf
    0,812.5,344.0,11.2,0.91
    0,1203.0,96.0,10.4,0.42     <- a second candidate in frame 0
    1,,,,                       <- no candidate in frame 1
Several rows may share a frame (all candidates, best first). Files written by older versions
(one row per frame) load the same way.

    load_candidates(path)  -> list (per frame) of lists of Detection
    load_detections(path)  -> list (per frame) of the single best Detection or None
"""
import csv
import os
from typing import List, Optional

from .base import Detection


def save_candidates(path: str, cands: List[List[Detection]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x", "y", "r", "conf"])
        for i, frame_c in enumerate(cands):
            # write an empty row for frames with nothing, so the file still has every frame
            # (otherwise empty frames at the end of a clip would just disappear on load)
            if not frame_c:
                w.writerow([i, "", "", "", ""])
            for d in frame_c:
                w.writerow([i, f"{d.x:.2f}", f"{d.y:.2f}", f"{d.r:.2f}", f"{d.conf:.4f}"])


# older one-detection-per-frame version, just wraps each detection in a list
def save_detections(path: str, dets: List[Optional[Detection]]) -> None:
    save_candidates(path, [[d] if d is not None else [] for d in dets])


def load_candidates(path: str) -> List[List[Detection]]:
    frames = {}
    n = 0
    with open(path) as f:
        for row in csv.DictReader(f):
            i = int(row["frame"])
            n = max(n, i + 1)  # number of frames = highest frame number + 1
            lst = frames.setdefault(i, [])
            if row["x"] != "":  # blank row = no candidate this frame
                lst.append(Detection(float(row["x"]), float(row["y"]),
                                     float(row["r"]), float(row["conf"])))
    # one list per frame (empty if nothing), best candidate first
    return [sorted(frames.get(i, []), key=lambda d: -d.conf) for i in range(n)]


def load_detections(path: str) -> List[Optional[Detection]]:
    return [c[0] if c else None for c in load_candidates(path)]
