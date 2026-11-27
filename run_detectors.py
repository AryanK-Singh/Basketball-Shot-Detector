"""
run_detectors.py - runs one ball detector over every clip in a folder and saves the
per-frame candidates. Detection is the slow step, so each method is run once and the
tracker, made/miss logic and evaluation scripts all read these saved files.

Usage:
    python run_detectors.py --method classical  --clips data/dev_clips
    python run_detectors.py --method pretrained --clips data/test_clips
    python run_detectors.py --method finetuned  --clips data/test_clips

Output:
    results/detections/<method>/<clip_id>.csv   candidates per frame (format in detectors/io.py)
    results/detections/<method>/_timing.csv     frames, seconds and fps per clip
Clips that already have a file are skipped; --redo runs them again.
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
    # each method gets its own folder so their results can be compared side by side
    out_dir = os.path.join(cfg.get("paths", {}).get("detections", "results/detections"), args.method)
    os.makedirs(out_dir, exist_ok=True)
    det = build_detector(args.method, cfg)

    timing_path = os.path.join(out_dir, "_timing.csv")
    timing = {}
    if os.path.exists(timing_path):  # keep one (latest) timing row per clip
        with open(timing_path) as f:
            timing = {r["clip_id"]: r for r in csv.DictReader(f)}
    # save the top k candidates per frame, not just the best one, so the tracker can pick the
    # one that fits the ball's path (the top detection is sometimes a head or another ball)
    k = int(cfg.get("candidates", {}).get("max_candidates", 5))
    clips = sorted(glob.glob(os.path.join(args.clips, "*.mp4")))
    print(f"{args.method}: {len(clips)} clips -> {out_dir}  (up to {k} candidates per frame)")

    for n, path in enumerate(clips, 1):
        clip_id = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(out_dir, clip_id + ".csv")
        if os.path.exists(out_path) and not args.redo:
            continue  # already done, so it's safe to stop and restart a long run
        cap = cv2.VideoCapture(path)
        det.reset()  # clear any per-clip state (e.g. the classical detector's background model)
        cands, t0 = [], time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cands.append(det.detect_all(frame, k))
        # timing only covers reading frames + detecting, not saving, so the fps numbers are comparable
        secs = time.perf_counter() - t0
        cap.release()
        save_candidates(out_path, cands)
        timing[clip_id] = {"clip_id": clip_id, "frames": len(cands), "seconds": f"{secs:.3f}",
                           "fps": f"{len(cands) / max(secs, 1e-9):.1f}"}
        # rewrite the timing file after every clip so nothing is lost if the run gets interrupted
        with open(timing_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["clip_id", "frames", "seconds", "fps"])
            w.writeheader()
            w.writerows(timing.values())
        # quick sanity check: how many frames had any detection, and how many extra candidates there were
        found = sum(bool(c) for c in cands)
        extra = sum(max(0, len(c) - 1) for c in cands)
        print(f"[{n}/{len(clips)}] {clip_id}: candidates in {found}/{len(cands)} frames"
              f" (+{extra} extra candidates)")


if __name__ == "__main__":
    main()
