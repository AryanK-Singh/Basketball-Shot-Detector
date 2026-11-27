"""
analyze_video.py - automatic mode: runs the whole pipeline on a full, uncut shooting video.
Finds the rim, splits the video into shot attempts, labels each one made/miss and gives the
shooting percentage. Nothing has to be cut, labelled or clicked beforehand.

Usage (repo root):
    python analyze_video.py --video raw_videos/own_01.mp4
    python analyze_video.py --video raw_videos/*.mp4 --method finetuned --stride 2
    python analyze_video.py --video raw_videos/test_03.mp4 --rim-from data/rim_points.json

Options:
    --method     classical | pretrained | finetuned  (ball detector, default finetuned)
    --stride N   only process every Nth frame (2 = about twice as fast)
    --rim-from   use the clicked rims in rim_points.json instead of detecting the rim
    --no-video   skip writing the annotated video

How it works:
  1. One pass over the video: ball detector on every processed frame, rim detector
     (fine-tuned YOLO's rim/hoop class) every few seconds.
  2. The Kalman tracker follows the ball through the whole video.
  3. Shot attempts = times the ball goes above rim height near the rim (rim bounces merged).
  4. Each attempt goes through the same made/miss rule as the clip pipeline.
  5. Results and an annotated video are written out.

Output folder results/auto/<video>_<method>_<auto_rim|manual_rim>/:
    shots.csv       shot number, start/end time, made/miss, reason
    summary.json    totals and shooting percentage
    rims.json       rim position over time (for checking)
    annotated.mp4   video with rim line, ball trail, running tally and made/miss banners
    detections_<method>_s<stride>.csv   cached ball detections, reused on reruns

Works best with a fixed camera (slow pans are followed), the rim in view and one ball in play.
Settings: config.yaml sections "auto", "tracker", "shot_logic".
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys

import cv2

from auto import RimFinder, find_attempts, load_auto_params, rim_at, smooth_rims
from config import build_detector, load_config
from detectors.io import load_candidates, save_candidates
from rim import get_rim
from shot_logic import decide
from tracking.kalman import track_clip


def process(video, method, cfg, out_dir, stride, rim_from):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid = os.path.splitext(os.path.basename(video))[0]
    ap = load_auto_params()
    # running YOLO for the rim on every frame is a waste since it barely moves,
    # so only check it every couple of seconds (counted in processed frames, hence / stride)
    rim_every = max(1, int(round(ap["rim_every_sec"] * fps / stride)))
    det_path = os.path.join(out_dir, f"detections_{method}_s{stride}.csv")
    rim_path = os.path.join(out_dir, f"rim_samples_s{stride}.json")

    # detections + rim samples are cached on disk, so a rerun (e.g. after tweaking the
    # shot logic) can skip the slow part and go straight to tracking
    need_dets = not os.path.exists(det_path)
    need_rims = rim_from is None and not os.path.exists(rim_path)
    if need_dets or need_rims:
        detector = build_detector(method, cfg) if need_dets else None
        if detector:
            detector.reset()
        finder = None
        if need_rims:
            ycfg = cfg.get("yolo", {})
            finder = RimFinder(ycfg["weights"]["finetuned"], imgsz=ycfg.get("imgsz", 640),
                               device=ycfg.get("device"))
        dets, i = [], 0
        print(f"{vid}: reading {n} frames (every {stride})...")
        while True:
            # skipped frames: grab() just moves past the frame without decoding it, much faster than read()
            if i % stride:
                if not cap.grab():
                    break
                i += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            p = i // stride  # index in "processed frame" units, which is what the tracker works in
            if detector:
                dets.append(detector.detect_all(frame, int(cfg.get('candidates', {}).get('max_candidates', 5))))
            if finder and p % rim_every == 0:
                finder.detect(frame, p)
            i += 1
            # rough progress print every ~10% (the < stride check is so we don't skip past it)
            if n and i % max(1, n // 10) < stride:
                print(f"  {100 * i // n}%")
        if detector:
            save_candidates(det_path, dets)
        if finder:
            json.dump(finder.samples, open(rim_path, "w"))
    cap.release()

    dets = load_candidates(det_path)
    tfps = fps / stride  # effective frame rate of the track after skipping frames
    if rim_from:
        # manual mode: turn the clicked rim points into the same (frame, rim) timeline format
        # the auto rim finder produces, so everything after this doesn't care where it came from
        rims = json.load(open(rim_from))
        if vid not in rims:
            raise SystemExit(f"{vid} not in {rim_from}")
        timeline = [(p, get_rim(rims, vid, p * stride)) for p in range(0, len(dets), rim_every)]
    else:
        samples = [tuple(s) for s in json.load(open(rim_path))]
        if not samples:
            raise SystemExit(f"{vid}: rim never detected. Check the hoop is visible, lower auto: "
                             f"rim_conf in config.yaml, or use --rim-from with clicked rim points.")
        # median smoothing gets rid of the odd bad detection (e.g. a frame where YOLO boxed the backboard)
        timeline = smooth_rims(samples, ap["rim_smooth"])
    json.dump({"stride": stride, "fps": fps, "timeline": timeline},
              open(os.path.join(out_dir, "rims.json"), "w"))

    track = track_clip(dets, tfps)
    shots = []
    for k, (ws, we) in enumerate(find_attempts(track, timeline, tfps), 1):
        # use the rim from the middle of the attempt, in case the camera drifted during the video
        rim = rim_at(timeline, (ws + we) // 2)
        dec = decide(track[ws: we + 1], rim, fps=tfps)
        # decide() gives frames relative to the window, so shift back to whole-video frames.
        # if there's no crossing frame (e.g. "never above rim") just show the result at the end of the window
        dframe = ws + dec["frame"] if dec["frame"] is not None else we
        # everything below is converted back to ORIGINAL video frames (multiply by stride)
        shots.append({"shot": k, "start_frame": ws * stride, "end_frame": we * stride + stride - 1,
                      "decision_frame": dframe * stride, "start_sec": round(ws * stride / fps, 2),
                      "end_sec": round((we * stride + stride - 1) / fps, 2),
                      "result": dec["label"], "reason": dec["reason"]})
    return fps, n, track, timeline, shots


def write_results(out_dir, vid, method, shots):
    with open(os.path.join(out_dir, "shots.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(shots[0].keys()) if shots else ["shot"])
        w.writeheader()
        w.writerows(shots)
    made = sum(s["result"] == "made" for s in shots)
    summary = {"video": vid, "method": method, "shots": len(shots), "made": made,
               "missed": len(shots) - made,
               "percentage": round(100 * made / len(shots), 1) if shots else None}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    return summary


def render(video, out_dir, fps, stride, track, timeline, shots):
    cap = cv2.VideoCapture(video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # write with OpenCV's mp4v first (always available), then re-encode with ffmpeg at the end
    raw = os.path.join(out_dir, "annotated_mp4v.mp4")
    writer = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    s = max(0.6, H / 720)  # text scale
    trail = max(2, int(0.4 * fps / stride))  # show about the last 0.4s of ball positions
    banner_len = int(1.0 * fps)  # MADE/MISS banner stays up for 1 second
    i, done, made = 0, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # the track only has one entry per processed frame, so map this video frame onto it
        p = min(i // stride, len(track) - 1)
        rim = rim_at(timeline, p)
        if rim:
            cv2.line(frame, (rim["left"], rim["y"]), (rim["right"], rim["y"]), (0, 255, 0), max(2, int(2 * s)))
        for j in range(max(0, p - trail), p + 1):
            t = track[j]
            if t is not None:
                # orange = Kalman was coasting (predicting with no detection), yellow = actually detected
                cv2.circle(frame, (int(t[0]), int(t[1])), max(3, int(4 * s)),
                           (0, 140, 255) if len(t) > 2 and t[2] else (0, 255, 255), -1)
        # only count a shot in the tally once we reach the frame where it was decided,
        # otherwise the score would update before the ball even gets to the rim
        while done < len(shots) and i >= shots[done]["decision_frame"]:
            made += shots[done]["result"] == "made"
            done += 1
        active = [sh for sh in shots if sh["start_frame"] <= i <= sh["end_frame"]]
        if active:
            cv2.putText(frame, f"shot {active[0]['shot']}", (int(20 * s), int(95 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, (255, 255, 255), max(1, int(2 * s)))
        pct = f"{100 * made / done:.0f}%" if done else "-"
        cv2.putText(frame, f"Made {made} / {done}  ({pct})", (int(20 * s), int(50 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s, (255, 255, 255), max(2, int(3 * s)))
        recent = [sh for sh in shots if 0 <= i - sh["decision_frame"] < banner_len]
        if recent:
            sh = recent[-1]
            text, col = ("MADE", (0, 200, 0)) if sh["result"] == "made" else ("MISS", (0, 0, 230))
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2.5 * s, int(6 * s))
            cv2.putText(frame, text, ((W - tw) // 2, int(H * 0.2) + th), cv2.FONT_HERSHEY_SIMPLEX,
                        2.5 * s, col, max(3, int(6 * s)))
        writer.write(frame)
        i += 1
    cap.release()
    writer.release()
    final = os.path.join(out_dir, "annotated.mp4")
    if shutil.which("ffmpeg"):  # H.264 so any player can open it
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", final])
        if r.returncode == 0:
            os.remove(raw)
            return final
    os.replace(raw, final)
    return final


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", nargs="+", required=True)
    p.add_argument("--method", default="finetuned", choices=["classical", "pretrained", "finetuned"])
    p.add_argument("--stride", type=int, default=1, help="process every Nth frame (2 = twice as fast)")
    p.add_argument("--rim-from", help="use clicked rim points (rim_points.json) instead of auto rim")
    p.add_argument("--out", default="results/auto")
    p.add_argument("--no-video", action="store_true", help="skip the annotated video")
    p.add_argument("--config", default="config.yaml")
    args = p.parse_args()

    cfg = load_config(args.config)
    # expand wildcards ourselves too (Windows shells don't), and keep the raw name if nothing matched
    # so process() gives a proper "cannot open" error
    videos = [v for pat in args.video for v in (glob.glob(pat) or [pat])]
    for video in videos:
        vid = os.path.splitext(os.path.basename(video))[0]
        tag = "manual_rim" if args.rim_from else "auto_rim"
        # separate output folder per method / rim source so runs don't overwrite each other
        out_dir = os.path.join(args.out, f"{vid}_{args.method}_{tag}")
        os.makedirs(out_dir, exist_ok=True)
        fps, n, track, timeline, shots = process(video, args.method, cfg, out_dir,
                                                 args.stride, args.rim_from)
        summary = write_results(out_dir, vid, args.method, shots)
        print(f"{vid}: {summary['shots']} shots, {summary['made']} made, {summary['missed']} missed"
              + (f"  ({summary['percentage']}%)" if summary["shots"] else ""))
        if not args.no_video:
            print("  annotated video:", render(video, out_dir, fps, args.stride, track, timeline, shots))
        print("  results:", out_dir)


if __name__ == "__main__":
    sys.exit(main())
