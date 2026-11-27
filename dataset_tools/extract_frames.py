"""
extract_frames.py - saves a few frames from each clip for labelling ball/hoop boxes in Roboflow.

Usage:
    python extract_frames.py --clips data/test_clips --out data/frames_to_label --per-clip 3

Frames are evenly spaced over the middle 80% of each clip (the first and last 10% are
mostly before the shot or after the ball has gone). File names keep the clip id,
<clip_id>_f<frame>.jpg, so every frame can be traced back to its video. That is what keeps
training and test frames from the same video apart.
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
            continue  # broken or super short clip
        # only take frames from the middle 80% of the clip, the start and end are mostly
        # the shooter getting ready or the ball already gone
        lo, hi = int(n * 0.1), max(int(n * 0.9), int(n * 0.1) + 1)
        idxs = np.linspace(lo, hi - 1, args.per_clip).astype(int)
        clip_id = os.path.splitext(os.path.basename(path))[0]
        # set() because short clips can round two positions to the same frame
        for i in sorted(set(idxs)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if ok:
                # the clip id + frame number in the name is what lets the eval scripts match
                # labelled frames back to the right clip later on
                cv2.imwrite(os.path.join(args.out, f"{clip_id}_f{i:05d}.jpg"), frame)
                total += 1
        cap.release()
    print(f"Wrote {total} frames to {args.out}")


if __name__ == "__main__":
    main()
