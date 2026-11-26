"""
debug_viewer.py - play clips with detections, track, rim line and the made/miss decision drawn on.
Use it on DEV clips to debug the tracker and the made/miss rule, and later on test clips
to collect failure-case images (press "s").

Usage (from the repo root), after run_detectors.py has saved detections:
    python tools/debug_viewer.py --clips data/dev_clips --method pretrained
    python tools/debug_viewer.py --clips data/dev_clips --method classical --only-wrong
    python tools/debug_viewer.py --clips data/dev_clips --method finetuned --clip test_07_shot004 --no-kalman

What it draws:
    green line + ticks  rim (from data/rim_points.json)
    blue circles        ball candidates this frame (thick = most confident)
    grey circle + cross candidate removed by the static filter (doesn't move: light, logo...)
    yellow trail        tracked position (orange dots = coasting, i.e. predicted with no detection)
    magenta X           where the decision says the ball crossed rim height
    top text            true label (labels.csv), predicted label, CORRECT / WRONG, decision reason

The track and decision come from your own code, if it exists yet:
    tracking/kalman.py : track_clip(dets, fps, use_kalman=True) -> list of (x, y) / (x, y, coasting) / None per frame
    shot_logic.py      : decide(track, rim) -> {"label": "made"|"miss", "crossing": (x, y) or None,
                                                  "frame": int or None, "reason": str}
Until those exist, the viewer shows detections and the rim only.

Keys:
    space play/pause   d/a next/prev frame   n/p next/prev clip
    s save this frame to results/failures/<method>/   q quit
"""
import argparse
import csv
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detectors.io import load_candidates  # noqa: E402
from tracking.candidates import remove_static  # noqa: E402
from rim import get_rim  # noqa: E402

try:
    from tracking.kalman import track_clip
except ImportError:
    track_clip = None
try:
    from shot_logic import decide
except ImportError:
    decide = None

MAX_W, MAX_H = 1280, 720
TRAIL = 20  # frames of track trail to draw


def load_labels(clip_dir):
    path = os.path.join(clip_dir, "labels.csv")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {r["clip_id"]: r for r in csv.DictReader(f)}


def analyse(clip_id, labels, rims, det_dir, use_kalman, fps):
    """Load detections and run your tracker / decision (if present) for one clip."""
    det_path = os.path.join(det_dir, clip_id + ".csv")
    dets = None
    if os.path.exists(det_path):
        kept, removed = remove_static(load_candidates(det_path), fps)
        dets = (kept, removed)
    meta = labels.get(clip_id, {})
    rim = get_rim(rims, meta.get("source_video", clip_id.rsplit("_shot", 1)[0]),
                  int(float(meta.get("start_frame", 0) or 0)), clip_id)
    track = decision = None
    if dets is not None and track_clip is not None:
        track = track_clip(dets[0], fps, use_kalman=use_kalman, static_params={"static_filter": False})
    if track is not None and rim is not None and decide is not None:
        decision = decide(track, rim, fps=fps)
    return dets, rim, track, decision, meta.get("label")


def overlay(frame, i, dets, rim, track, decision, truth, clip_id, method):
    s = min(1.0, MAX_W / frame.shape[1], MAX_H / frame.shape[0])
    img = cv2.resize(frame, None, fx=s, fy=s) if s < 1 else frame.copy()
    P = lambda x, y: (int(x * s), int(y * s))  # noqa: E731

    if rim:
        cv2.line(img, P(rim["left"], rim["y"]), P(rim["right"], rim["y"]), (0, 255, 0), 2)
        for x in (rim["left"], rim["right"]):
            cv2.line(img, P(x, rim["y"] - 8), P(x, rim["y"] + 8), (0, 255, 0), 2)
    if track:
        for j in range(max(0, i - TRAIL), min(i + 1, len(track))):
            t = track[j]
            if t is None:
                continue
            coasting = len(t) > 2 and bool(t[2])
            cv2.circle(img, P(t[0], t[1]), 3, (0, 140, 255) if coasting else (0, 255, 255), -1)
    if dets:
        kept, removed = dets
        if i < len(removed):
            for d in removed[i]:  # static (fixture) candidates: grey with a cross
                cv2.circle(img, P(d.x, d.y), max(int(d.r * s), 3), (150, 150, 150), 1)
                cv2.drawMarker(img, P(d.x, d.y), (150, 150, 150), cv2.MARKER_CROSS, 8, 1)
        if i < len(kept):
            for k, d in enumerate(kept[i]):  # kept candidates: blue (thick = most confident)
                cv2.circle(img, P(d.x, d.y), max(int(d.r * s), 3), (255, 0, 0), 2 if k == 0 else 1)
    if decision and decision.get("crossing"):
        cx, cy = P(*decision["crossing"])
        cv2.drawMarker(img, (cx, cy), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2)

    pred = decision["label"] if decision else "-"
    verdict = "" if not decision or not truth else ("CORRECT" if pred == truth else "WRONG")
    lines = [f"{clip_id}  [{method}]  frame {i}",
             f"true: {truth or '?'}   predicted: {pred}   {verdict}"]
    if decision and decision.get("reason"):
        lines.append(f"reason: {decision['reason']}")
    if dets is None:
        lines.append("no detections file - run run_detectors.py first")
    elif track_clip is None:
        lines.append("tracking/kalman.py not found: showing detections only")
    elif decide is None:
        lines.append("shot_logic.py not found: no decision yet")
    for k, text in enumerate(lines):
        colour = (0, 0, 255) if (k == 1 and verdict == "WRONG") else (0, 255, 255)
        cv2.putText(img, text, (10, 25 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", required=True, help="folder of clips with labels.csv (e.g. data/dev_clips)")
    p.add_argument("--method", required=True, choices=["classical", "pretrained", "finetuned"])
    p.add_argument("--detections", default="results/detections")
    p.add_argument("--rims", default="data/rim_points.json")
    p.add_argument("--clip", help="show only this clip id")
    p.add_argument("--only-wrong", action="store_true", help="only clips where the decision is wrong")
    p.add_argument("--no-kalman", action="store_true")
    args = p.parse_args()

    labels = load_labels(args.clips)
    rims = json.load(open(args.rims)) if os.path.exists(args.rims) else {}
    det_dir = os.path.join(args.detections, args.method)
    clip_ids = sorted(f[:-4] for f in os.listdir(args.clips) if f.endswith(".mp4"))
    if args.clip:
        clip_ids = [c for c in clip_ids if c == args.clip]
    if args.only_wrong:
        if decide is None or track_clip is None:
            raise SystemExit("--only-wrong needs tracking/kalman.py and shot_logic.py")
        keep = []
        for c in clip_ids:
            fps = cv2.VideoCapture(os.path.join(args.clips, c + ".mp4")).get(cv2.CAP_PROP_FPS) or 30
            _, _, _, dec, truth = analyse(c, labels, rims, det_dir, not args.no_kalman, fps)
            if dec and truth and dec["label"] != truth:
                keep.append(c)
        print(f"{len(keep)} wrong out of {len(clip_ids)} clips")
        clip_ids = keep
    if not clip_ids:
        raise SystemExit("No clips to show.")

    ci, playing = 0, False
    fail_dir = os.path.join("results", "failures", args.method)
    while 0 <= ci < len(clip_ids):
        clip_id = clip_ids[ci]
        cap = cv2.VideoCapture(os.path.join(args.clips, clip_id + ".mp4"))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        dets, rim, track, decision, truth = analyse(clip_id, labels, rims, det_dir,
                                                    not args.no_kalman, fps)
        i, frame_i, frame, nav = 0, -1, None, None
        while nav is None:
            if i != frame_i:
                if i != frame_i + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, frame = cap.read()
                if not ok:
                    i, playing = max(frame_i, 0), False
                    if frame is None:
                        nav = 1
                    continue
                frame_i = i
            img = overlay(frame, i, dets, rim, track, decision, truth, clip_id, args.method)
            cv2.imshow("debug_viewer", img)
            key = cv2.waitKey(max(1, int(1000 / fps)) if playing else 0) & 0xFF
            if key == 255 and playing:
                if i < n - 1:
                    i += 1
                else:
                    playing = False
                continue
            if key == ord("q"):
                nav = "quit"
            elif key == ord(" "):
                playing = not playing
            elif key == ord("d"):
                i = min(i + 1, n - 1)
            elif key == ord("a"):
                i = max(i - 1, 0)
            elif key == ord("n"):
                nav = 1
            elif key == ord("p"):
                nav = -1
            elif key == ord("s"):
                os.makedirs(fail_dir, exist_ok=True)
                out = os.path.join(fail_dir, f"{clip_id}_f{i:04d}.png")
                cv2.imwrite(out, img)
                print(f"saved {out}")
        cap.release()
        if nav == "quit":
            break
        ci += nav
        if ci < 0:
            ci = 0
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
