"""
Detection evaluation: does each method put the ball where your Roboflow annotations say it is?

Usage (repo root, after run_detectors.py on the TEST clips for each method):
    python evaluation/eval_detection.py --gt data/test_frames_gt --clips data/test_clips

Ground truth = the YOLOv8 export from Roboflow. Classes are read from its data.yaml:
    target_basketball  the ball being shot (the only thing a detection should find)
    extra_basketball   other visible balls (used to explain wrong detections)
Frame and clip come from each image's file name (test_03_shot004_f00031_jpg.rf.xxx.jpg ->
clip test_03_shot004, frame 31), so Roboflow's renaming is fine.

Detections: the best candidate per frame after the static filter (as the pipeline uses).
candidate_recall = share of frames with a visible target where it was among ANY candidate.

A detection is CORRECT if its centre is within `--tol` ball radii of the target_ball centre
(ball radius = half the larger side of the annotated box).

Per frame, for each method:
    TP   target visible, detection on it
    FN   target visible, no detection                         (missed)
    FN+FP target visible, detection elsewhere                  (wrong place)
    FP   no target, but a detection                           (false alarm)
    TN   no target, no detection
Wrong-place detections and false alarms are split into "on a background ball" vs "elsewhere".

Outputs (results/detection/):
    summary.csv     precision, recall, F1, error types, mean centre error, speed per method
    by_video.csv    the same per source video
    per_frame.csv   every frame's outcome, for failure analysis
"""
import argparse
import csv
import glob
import os
import re
import sys

import cv2
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detectors.io import load_candidates  # noqa: E402
from tracking.candidates import remove_static  # noqa: E402
from evaluation.common import METHODS, load_sources, print_table, video_of, write_csv  # noqa: E402

NAME_RE = re.compile(r"^(?P<clip>.+?_shot\d+)_f(?P<frame>\d+)")


def load_ground_truth(gt_dir, target_name, background_name):
    yamls = glob.glob(os.path.join(gt_dir, "**", "data.yaml"), recursive=True)
    if not yamls:
        raise SystemExit(f"No data.yaml under {gt_dir} - unzip the Roboflow YOLOv8 export there.")
    cfg = yaml.safe_load(open(yamls[0]))
    names = cfg["names"] if isinstance(cfg["names"], list) else [cfg["names"][k] for k in sorted(cfg["names"])]
    if target_name not in names:
        raise SystemExit(f"Class '{target_name}' not in {names}; pass --target with the right name.")
    t_id = names.index(target_name)
    b_id = names.index(background_name) if background_name in names else None

    frames = []
    images = [p for p in glob.glob(os.path.join(gt_dir, "**", "images", "*"), recursive=True)
              if p.lower().endswith((".jpg", ".jpeg", ".png"))]
    for img in sorted(images):
        m = NAME_RE.match(os.path.basename(img))
        if not m:
            print(f"  cannot read clip/frame from {os.path.basename(img)}, skipped")
            continue
        lbl = os.path.join(os.path.dirname(os.path.dirname(img)), "labels",
                           os.path.splitext(os.path.basename(img))[0] + ".txt")
        targets, backgrounds = [], []
        if os.path.exists(lbl):
            for line in open(lbl):
                parts = line.split()
                if len(parts) != 5:
                    continue  # skip polygons / malformed lines
                c, x, y, w, h = int(parts[0]), *map(float, parts[1:])
                (targets if c == t_id else backgrounds if c == b_id else []).append((x, y, w, h))
        if len(targets) > 1:
            print(f"  {os.path.basename(img)}: {len(targets)} {target_name} boxes, using the largest")
            targets = [max(targets, key=lambda b: b[2] * b[3])]
        frames.append({"clip": m["clip"], "frame": int(m["frame"]),
                       "target": targets[0] if targets else None, "backgrounds": backgrounds})
    return frames


def clip_size(clips_dir, clip, cache={}):
    if clip not in cache:
        cap = cv2.VideoCapture(os.path.join(clips_dir, clip + ".mp4"))
        cache[clip] = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    return cache[clip]


def to_pixels(box, size):
    x, y, w, h = box
    W, H = size
    return x * W, y * H, max(w * W, h * H) / 2  # centre x, centre y, radius


def score(rows):
    tp = sum(r["outcome"] == "TP" for r in rows)
    fn = sum(r["outcome"] in ("FN", "wrong_place") for r in rows)
    fp = sum(r["outcome"] in ("FP", "wrong_place") for r in rows)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    errs = [r["error_px"] for r in rows if r["outcome"] == "TP"]
    return {"frames": len(rows), "with_target": sum(r["has_target"] for r in rows),
            "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else float("nan"),
            "TP": tp, "missed": sum(r["outcome"] == "FN" for r in rows),
            "wrong_place": sum(r["outcome"] == "wrong_place" for r in rows),
            "false_alarm": sum(r["outcome"] == "FP" for r in rows),
            "on_background_ball": sum(r["on_background"] for r in rows),
            "mean_centre_error_px": sum(errs) / len(errs) if errs else float("nan"),
            "candidate_recall": (sum(r["target_in_candidates"] for r in rows if r["has_target"])
                                 / max(1, sum(r["has_target"] for r in rows)))}


def mean_fps(det_root, method):
    path = os.path.join(det_root, method, "_timing.csv")
    if not os.path.exists(path):
        return float("nan")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    frames = sum(int(r["frames"]) for r in rows)
    secs = sum(float(r["seconds"]) for r in rows)
    return frames / secs if secs else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt", default="data/test_frames_gt")
    p.add_argument("--clips", default="data/test_clips")
    p.add_argument("--methods", nargs="*", default=METHODS)
    p.add_argument("--detections", default="results/detections")
    p.add_argument("--target", default="target_basketball")
    p.add_argument("--background", default="extra_basketball")
    p.add_argument("--tol", type=float, default=1.0, help="match distance in ball radii")
    p.add_argument("--sources", default="data/sources.csv")
    p.add_argument("--out", default="results/detection")
    args = p.parse_args()

    gt = load_ground_truth(args.gt, args.target, args.background)
    # only score frames whose clip is in this clip folder (e.g. a video moved to dev is excluded)
    in_folder = {f[:-4] for f in os.listdir(args.clips) if f.endswith(".mp4")}
    dropped = sum(g["clip"] not in in_folder for g in gt)
    gt = [g for g in gt if g["clip"] in in_folder]
    if dropped:
        print(f"Skipped {dropped} annotated frames from clips not in {args.clips}")
    sources = load_sources(args.sources)
    print(f"{len(gt)} annotated frames, {sum(g['target'] is not None for g in gt)} with a {args.target}")

    summary, by_video, per_frame = [], [], []
    for method in args.methods:
        rows, cache = [], {}
        for g in gt:
            path = os.path.join(args.detections, method, g["clip"] + ".csv")
            if not os.path.exists(path):
                continue
            if path not in cache:
                fps = cv2.VideoCapture(os.path.join(args.clips, g["clip"] + ".mp4")).get(cv2.CAP_PROP_FPS) or 30
                cache[path] = remove_static(load_candidates(path), fps)[0]  # same as the pipeline
            cands = cache[path]
            fc = cands[g["frame"]] if g["frame"] < len(cands) else []
            d = fc[0] if fc else None  # best remaining candidate
            size = clip_size(args.clips, g["clip"])
            bgs = [to_pixels(b, size) for b in g["backgrounds"]]
            on_bg = d is not None and any((d.x - bx) ** 2 + (d.y - by) ** 2 <= (args.tol * br) ** 2
                                          for bx, by, br in bgs)
            err, cand_hit = None, False
            if g["target"] is not None:
                tx, ty, tr = to_pixels(g["target"], size)
                cand_hit = any((c.x - tx) ** 2 + (c.y - ty) ** 2 <= (args.tol * tr) ** 2 for c in fc)
                if d is None:
                    outcome = "FN"
                else:
                    err = ((d.x - tx) ** 2 + (d.y - ty) ** 2) ** 0.5
                    outcome = "TP" if err <= args.tol * tr else "wrong_place"
            else:
                outcome = "TN" if d is None else "FP"
            vid = video_of(g["clip"])
            rows.append({"method": method, "clip": g["clip"], "frame": g["frame"], "video": vid,
                         "camera_angle": sources.get(vid, {}).get("camera_angle", ""),
                         "has_target": int(g["target"] is not None), "outcome": outcome,
                         "on_background": int(on_bg and outcome != "TP"), "error_px": err,
                         "target_in_candidates": int(cand_hit)})
        if not rows:
            print(f"{method}: no detections in {args.detections}/{method} for these clips - run run_detectors.py")
            continue
        summary.append({"method": method, **score(rows),
                        "speed_fps": mean_fps(args.detections, method)})
        for key in ("video", "camera_angle"):
            groups = {}
            for r in rows:
                groups.setdefault(r[key], []).append(r)
            for k, grp in sorted(groups.items()):
                by_video.append({"method": method, "by": key, "group": k, **score(grp)})
        per_frame += rows

    write_csv(os.path.join(args.out, "summary.csv"), summary)
    write_csv(os.path.join(args.out, "by_video.csv"), by_video)
    write_csv(os.path.join(args.out, "per_frame.csv"), per_frame)
    if summary:
        print_table(summary, ["method", "frames", "precision", "recall", "f1", "missed",
                              "wrong_place", "false_alarm", "on_background_ball",
                              "mean_centre_error_px", "candidate_recall", "speed_fps"])
    print(f"\nSaved {args.out}/summary.csv, by_video.csv, per_frame.csv")


if __name__ == "__main__":
    main()
