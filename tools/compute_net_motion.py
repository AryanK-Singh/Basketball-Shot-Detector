"""
compute_net_motion.py - measure net motion (frame differencing below the rim) for every clip.
Rerun with --redo if rims or the net: box settings in config.yaml change.

Usage (repo root):
    python tools/compute_net_motion.py --clips data/dev_clips
    python tools/compute_net_motion.py --clips data/test_clips
Writes results/net_motion/<clip folder>/<clip_id>.csv  (frame, motion)
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from net_motion import clip_motion, save_series  # noqa: E402
from rim import get_rim  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", required=True)
    p.add_argument("--rims", default="data/rim_points.json")
    p.add_argument("--out", default="results/net_motion")
    p.add_argument("--redo", action="store_true")
    args = p.parse_args()

    rims = json.load(open(args.rims))
    with open(os.path.join(args.clips, "labels.csv"), newline="") as f:
        rows = [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    out_dir = os.path.join(args.out, os.path.basename(os.path.normpath(args.clips)))
    done = 0
    for i, r in enumerate(rows, 1):
        out = os.path.join(out_dir, r["clip_id"] + ".csv")
        if os.path.exists(out) and not args.redo:
            continue
        rim = get_rim(rims, r["source_video"], int(float(r["start_frame"] or 0)), r["clip_id"])
        if rim is None:
            print(f"  no rim for {r['clip_id']}, skipped")
            continue
        save_series(out, clip_motion(os.path.join(args.clips, r["clip_id"] + ".mp4"), rim))
        done += 1
        if i % 20 == 0:
            print(f"  {i}/{len(rows)}")
    print(f"Net motion for {done} clips -> {out_dir}")


if __name__ == "__main__":
    main()
