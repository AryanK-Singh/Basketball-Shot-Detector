"""
Run one detector over every clip in a folder and save per-frame detections.
Run each method ONCE; the tracker, make/miss logic and all experiments then reuse these files.

Usage:
    python run_detectors.py --method classical  --clips data/dev_clips
    python run_detectors.py --method pretrained --clips data/test_clips
    python run_detectors.py --method finetuned  --clips data/test_clips

Writes results/detections/<method>/<clip_id>.csv  (one row per frame)
and    results/detections/<method>/_timing.csv   (frames, seconds, fps per clip)
Existing files are skipped unless --redo.
"""
import argparse
import csv
import glob
import os
import time

import cv2

from config import build_detector, load_config
from detectors.io import save_candidates


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=["classical", "pretrained", "finetuned"])
    p.add_argument("--clips", required=True, help="folder of clip .mp4 files")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--redo", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    out_dir = os.path.join(cfg.get("paths", {}).get("detections", "results/detections"), args.method)
    os.makedirs(out_dir, exist_ok=True)
    det = build_detector(args.method, cfg)

    timing_path = os.path.join(out_dir, "_timing.csv")
    timing = {}
    if os.path.exists(timing_path):  # keep one (latest) timing row per clip
        with open(timing_path) as f:
            timing = {r["clip_id"]: r for r in csv.DictReader(f)}
    k = int(cfg.get("candidates", {}).get("max_candidates", 5))
    clips = sorted(glob.glob(os.path.join(args.clips, "*.mp4")))
    print(f"{args.method}: {len(clips)} clips -> {out_dir}  (up to {k} candidates per frame)")

    for n, path in enumerate(clips, 1):
        clip_id = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(out_dir, clip_id + ".csv")
        if os.path.exists(out_path) and not args.redo:
            continue
        cap = cv2.VideoCapture(path)
        det.reset()
        cands, t0 = [], time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cands.append(det.detect_all(frame, k))
        secs = time.perf_counter() - t0
        cap.release()
        save_candidates(out_path, cands)
        timing[clip_id] = {"clip_id": clip_id, "frames": len(cands), "seconds": f"{secs:.3f}",
                           "fps": f"{len(cands) / max(secs, 1e-9):.1f}"}
        with open(timing_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["clip_id", "frames", "seconds", "fps"])
            w.writeheader()
            w.writerows(timing.values())
        found = sum(bool(c) for c in cands)
        extra = sum(max(0, len(c) - 1) for c in cands)
        print(f"[{n}/{len(clips)}] {clip_id}: candidates in {found}/{len(cands)} frames"
              f" (+{extra} extra candidates)")


if __name__ == "__main__":
    main()
