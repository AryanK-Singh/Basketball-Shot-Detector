"""
check_rims.py - draw the saved rim on one frame of EVERY clip, as a grid image per video,
so misplaced rims (camera cuts, zooms, pans in edited videos) are easy to spot.

Usage (repo root):
    python tools/check_rims.py --clips data/dev_clips
    python tools/check_rims.py --clips data/test_clips
Writes results/rim_check/<video>.jpg. Each tile = one clip (frame at --at of its length),
with the rim line in green, the clip id and its raw-video start frame (use that frame
number in rim_clicker.py to start a new segment where the rim moved).
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rim import get_rim  # noqa: E402

TILE_W, COLS = 480, 4


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", required=True)
    p.add_argument("--rims", default="data/rim_points.json")
    p.add_argument("--at", type=float, default=0.5, help="which point of each clip to show (0-1)")
    p.add_argument("--out", default="results/rim_check")
    args = p.parse_args()

    rims = json.load(open(args.rims))
    with open(os.path.join(args.clips, "labels.csv"), newline="") as f:
        rows = [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    by_video = {}
    for r in rows:
        by_video.setdefault(r["source_video"], []).append(r)
    os.makedirs(args.out, exist_ok=True)

    for vid, clips in sorted(by_video.items()):
        tiles = []
        for r in sorted(clips, key=lambda r: int(float(r["start_frame"]))):
            cap = cv2.VideoCapture(os.path.join(args.clips, r["clip_id"] + ".mp4"))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * args.at))
            ok, frame = cap.read()
            cap.release()
            if not ok:
                continue
            start = int(float(r["start_frame"]))
            rim = get_rim(rims, vid, start, r["clip_id"])
            if rim:
                t = max(2, frame.shape[1] // 400)
                cv2.line(frame, (rim["left"], rim["y"]), (rim["right"], rim["y"]), (0, 255, 0), t)
                for x in (rim["left"], rim["right"]):
                    cv2.line(frame, (x, rim["y"] - 6 * t), (x, rim["y"] + 6 * t), (0, 255, 0), t)
            s = TILE_W / frame.shape[1]
            tile = cv2.resize(frame, None, fx=s, fy=s)
            own = r["clip_id"] in rims.get("_clips", {})
            label = f"{r['clip_id'].rsplit('_shot', 1)[1]}  start {start}  {r['label']}" + ("  [clip rim]" if own else "")
            cv2.rectangle(tile, (0, 0), (TILE_W, 24), (0, 0, 0), -1)
            cv2.putText(tile, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255) if rim else (0, 0, 255), 1)
            tiles.append(tile)
        if not tiles:
            continue
        h = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
        while len(tiles) % COLS:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)])
        out = os.path.join(args.out, f"{vid}.jpg")
        cv2.imwrite(out, grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{vid}: {len(clips)} clips -> {out}")


if __name__ == "__main__":
    main()
