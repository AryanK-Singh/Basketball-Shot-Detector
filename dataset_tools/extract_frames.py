"""
extract_frames.py - sample frames from clips so you can label ball/hoop boxes in Roboflow.

Usage:
    python extract_frames.py --clips data/test_clips --out data/frames_to_label --per-clip 3

Takes evenly spaced frames from each clip (skipping the first/last 10% where the ball
is often not in flight). Output names keep the clip id: <clip_id>_f<frame>.jpg
so you always know which video a frame came from (needed to avoid train/test leakage).
"""
import argparse
import glob
import os

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", required=True, help="folder of .mp4 clips")
    p.add_argument("--out", required=True)
    p.add_argument("--per-clip", type=int, default=3)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    total = 0
    for path in sorted(glob.glob(os.path.join(args.clips, "*.mp4"))):
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n < 3:
            continue
        lo, hi = int(n * 0.1), max(int(n * 0.9), int(n * 0.1) + 1)
        idxs = np.linspace(lo, hi - 1, args.per_clip).astype(int)
        clip_id = os.path.splitext(os.path.basename(path))[0]
        for i in sorted(set(idxs)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if ok:
                cv2.imwrite(os.path.join(args.out, f"{clip_id}_f{i:05d}.jpg"), frame)
                total += 1
        cap.release()
    print(f"Wrote {total} frames to {args.out}")


if __name__ == "__main__":
    main()
