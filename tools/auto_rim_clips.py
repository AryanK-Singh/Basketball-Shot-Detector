"""
auto_rim_clips.py - puts a rim on each clip automatically using the fine-tuned YOLO's
rim class (median over a few frames of the clip). Saved as per-clip rims under "_clips"
in rim_points.json. check_rims.py shows the results, and any bad ones can be re-clicked
with rim_clicker.py.

Usage (repo root):
    python tools/auto_rim_clips.py --clips data/dev_clips --videos test_06
    python tools/check_rims.py --clips data/dev_clips
    python tools/rim_clicker.py --clip-dir data/dev_clips --clips test_06_shot011 --redo

Options:
    --videos   only clips from these videos (default: every clip in the folder)
    --frames   frames sampled per clip (default 6)
    --redo     replace per-clip rims that already exist (otherwise they are kept)
Rim height inside the detected box comes from config.yaml  auto: rim_y_frac
(0.5 = middle of the box; worth comparing against a few clicked rims).
"""
import argparse
import json
import os
import statistics
import sys

import cv2

# add the repo root to the import path so this script can use the top-level modules
# even though it lives inside tools/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auto import RimFinder  # noqa: E402
from config import load_config  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", required=True, help="clip folder, e.g. data/dev_clips")
    p.add_argument("--videos", nargs="*", help="only clips of these videos (default: all)")
    p.add_argument("--rims", default="data/rim_points.json")
    p.add_argument("--frames", type=int, default=6, help="frames sampled per clip")
    p.add_argument("--redo", action="store_true")
    args = p.parse_args()

    cfg = load_config()
    ycfg = cfg.get("yolo", {})
    finder = RimFinder(ycfg["weights"]["finetuned"], imgsz=ycfg.get("imgsz", 640),
                       device=ycfg.get("device"))
    rims = json.load(open(args.rims)) if os.path.exists(args.rims) else {}
    # per-clip rims go under "_clips", the whole-video entries are left alone
    clip_rims = rims.setdefault("_clips", {})
    clips = sorted(f[:-4] for f in os.listdir(args.clips) if f.endswith(".mp4"))
    if args.videos:
        # clip ids look like test_06_shot011, so everything before "_shot" is the video id
        clips = [c for c in clips if c.rsplit("_shot", 1)[0] in args.videos]
    done = failed = 0
    for cid in clips:
        if cid in clip_rims and not args.redo:
            continue  # don't overwrite rims that are already there (they might be hand-clicked)
        cap = cv2.VideoCapture(os.path.join(args.clips, cid + ".mp4"))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finder.samples = []  # reuse the same model but start fresh for every clip
        # spread the sampled frames evenly over the clip, in case the ball or a player
        # blocks the rim in some of them
        for k in range(args.frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * k / args.frames))
            ok, frame = cap.read()
            if ok:
                finder.detect(frame, k)
        cap.release()
        if not finder.samples:
            failed += 1
            print(f"  {cid}: rim not found - click it with the rim clicker")
            continue
        # median over the samples, so one bad box doesn't throw the rim off
        clip_rims[cid] = {key: round(statistics.median(r[key] for _, r in finder.samples))
                          for key in ("left", "right", "y")}
        done += 1
    # only written once at the end, so stopping halfway through leaves the file as it was
    with open(args.rims, "w") as f:
        json.dump(rims, f, indent=2)
    print(f"Auto rims for {done} clips ({failed} not found). Now check: "
          f"python tools/check_rims.py --clips {args.clips}")


if __name__ == "__main__":
    main()
