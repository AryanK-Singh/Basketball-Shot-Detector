"""
rim_clicker.py - click the rim in each video and save it to data/rim_points.json.

Usage (repo root):
    python tools/rim_clicker.py                              # every dev + test video in data/sources.csv
    python tools/rim_clicker.py --videos test_03 test_17 --redo

Each video opens 5 s in. Two clicks define the rim:
    1st click   left edge of the rim (front edge, where the ball crosses)
    2nd click   right edge
The rim height is the average y of the two clicks. A zoom box follows the mouse for precision.

Keys:
    enter / space   save and move to the next video (needs both clicks)
    n               save as a camera segment and keep going (see below)
    r               clear the clicks
    d / a           1 second forward / back (if the rim is hidden in this frame)
    . / ,           1 frame forward / back
    l / j           10 seconds forward / back
    s               skip this video
    q               quit; everything saved so far is kept

Per-clip mode, for edited videos where the framing changes between shots:
    python tools/rim_clicker.py --clip-dir data/dev_clips --clips test_06            # all its clips
    python tools/rim_clicker.py --clip-dir data/dev_clips --clips test_06_shot011    # one clip
    The rim currently used for the clip is drawn in blue; enter keeps it, two clicks replace it.
    Saved under "_clips" in rim_points.json, where it overrides the video's rim.
    tools/check_rims.py shows the result.

Camera segments, for videos where the camera moves partway through:
    1. At the start of the video, click left and right, then press n.
    2. Move to the first frame after the camera moved (l / d / .), click left and right.
    3. n for another segment, or enter if it is the last one.
    Each segment starts at the frame where n / enter was pressed (the first one at frame 0).
    The clicked points stay on screen while moving through the video, which shows when
    the line stops lining up with the rim.

Output, keyed by video id (format described in rim.py):
    {"test_03": {"left": 812, "right": 868, "y": 344, "frame": 300},
     "test_06": {"segments": [{"from_frame": 0, ...}, {"from_frame": 5400, ...}]}}
"""
import argparse
import csv
import json
import os

import sys

import cv2

# add the repo root to the import path so this script can use the top-level modules
# even though it lives inside tools/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rim import get_rim  # noqa: E402

MAX_W, MAX_H = 1280, 720  # big videos get shrunk to fit this, clicks are scaled back up
ZOOM, ZOOM_SRC = 4, 40  # zoom factor, half-size of zoomed source area (display pixels)


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            text = f.read().strip()
        if not text:  # empty file, treat it like a fresh start
            return {}
        # stop with a clear message instead of a traceback (and don't overwrite a broken file,
        # which could lose every rim clicked so far)
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise SystemExit(f"{path} is not valid JSON ({e}). Fix it, or delete it to start over.")
    return {}


def video_ids_from_sources(sources, splits):
    with open(sources, encoding="utf-8") as f:
        return [r["video_id"] for r in csv.DictReader(f) if r["split"] in splits]


def click_video(path, start_sec=5.0, existing=None):
    """existing: the rim currently used (drawn in blue). Enter with no clicks keeps it."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Cannot open {path}")
        return "skip"
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    pos = min(int(start_sec * fps), max(n - 1, 0))
    # mouse is a 1-item list and scale lives in a dict so the mouse callback below can change
    # them (a nested function can't reassign a plain variable from the outer function)
    clicks, mouse, segments = [], [None], []
    state = {"scale": 1.0}

    def on_mouse(event, x, y, flags, param):
        mouse[0] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
            s = state["scale"]
            clicks.append((x / s, y / s))  # store in original pixels

    win = "rim_clicker"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    frame, frame_pos = None, -1
    try:
        while True:
            # only seek + decode when the frame changed, otherwise reuse it (seeking is slow)
            if pos != frame_pos:
                cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
                ok, frame = cap.read()
                if not ok:
                    # some videos report more frames than they can actually read near the end,
                    # so step back a second and try again
                    pos = max(0, pos - int(fps))
                    continue
                frame_pos = pos
                h, w = frame.shape[:2]
                state["scale"] = min(1.0, MAX_W / w, MAX_H / h)
            s = state["scale"]
            disp = cv2.resize(frame, None, fx=s, fy=s) if s < 1 else frame.copy()

            # in per-clip mode, show the rim that's currently being used in blue so you can
            # decide if it needs fixing at all
            if existing and not clicks:
                ey = int(existing["y"] * s)
                el, er = int(existing["left"] * s), int(existing["right"] * s)
                cv2.line(disp, (el, ey), (er, ey), (255, 128, 0), 2)
                for ex in (el, er):
                    cv2.line(disp, (ex, ey - 8), (ex, ey + 8), (255, 128, 0), 2)

            for i, (cx, cy) in enumerate(clicks):
                p = (int(cx * s), int(cy * s))
                cv2.circle(disp, p, 4, (0, 0, 255), -1)
                cv2.putText(disp, "L" if i == 0 else "R", (p[0] - 6, p[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            # preview the rim line once both edges are clicked (at the average height, same as what gets saved)
            if len(clicks) == 2:
                y = int((clicks[0][1] + clicks[1][1]) / 2 * s)
                cv2.line(disp, (int(clicks[0][0] * s), y), (int(clicks[1][0] * s), y), (0, 255, 0), 2)

            # on-screen instruction depends on how many clicks we have so far (0, 1 or 2)
            msg = ["click LEFT rim edge", "click RIGHT rim edge",
                   "enter = save, n = new camera segment, r = redo"][len(clicks)]
            if existing and not clicks:
                msg = "BLUE = current rim: enter = keep it, or click LEFT then RIGHT edge"
            cv2.putText(disp, f"{os.path.basename(path)}  t={pos / fps:.1f}s  frame {pos}  {msg}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if segments:
                cv2.putText(disp, f"segments saved: {len(segments)} (from frames "
                            f"{[s['from_frame'] for s in segments]})", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            if mouse[0] is not None:  # zoom box around the cursor, drawn top-right
                mx, my = mouse[0]
                dh, dw = disp.shape[:2]
                # cut out a small square around the cursor, blow it up with nearest-neighbour
                # (so pixels stay sharp) and draw a crosshair, makes it easy to hit the rim edge exactly
                x0, y0 = max(0, mx - ZOOM_SRC), max(0, my - ZOOM_SRC)
                x1, y1 = min(dw, mx + ZOOM_SRC), min(dh, my + ZOOM_SRC)
                if x1 > x0 and y1 > y0:
                    z = cv2.resize(disp[y0:y1, x0:x1], None, fx=ZOOM, fy=ZOOM,
                                   interpolation=cv2.INTER_NEAREST)
                    zh, zw = z.shape[:2]
                    cx, cy = (mx - x0) * ZOOM, (my - y0) * ZOOM
                    cv2.line(z, (cx, 0), (cx, zh), (255, 255, 255), 1)
                    cv2.line(z, (0, cy), (zw, cy), (255, 255, 255), 1)
                    if zw < dw and zh < dh - 40:  # only if it fits (40px down to stay under the text)
                        disp[40:40 + zh, dw - zw:dw] = z

            cv2.imshow(win, disp)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                return "quit"
            if key == ord("s"):
                return "skip"
            if key == ord("r"):
                clicks.clear()
            elif key == ord("d"):
                pos = min(pos + int(fps), n - 1)
            elif key == ord("a"):
                pos = max(pos - int(fps), 0)
            elif key == ord("."):
                pos = min(pos + 1, n - 1)
            elif key == ord(","):
                pos = max(pos - 1, 0)
            elif key == ord("l"):
                pos = min(pos + int(10 * fps), n - 1)
            elif key == ord("j"):
                pos = max(pos - int(10 * fps), 0)
            elif key in (13, 10, ord(" "), ord("n")) and len(clicks) == 2:
                (lx, ly), (rx, ry) = sorted(clicks)  # left = smaller x, whatever the click order
                rim = {"left": round(lx), "right": round(rx), "y": round((ly + ry) / 2)}
                # segment mode: the first segment always starts at frame 0, the later ones start
                # at whatever frame you're on when you save them
                if key == ord("n") or segments:
                    segments.append({"from_frame": 0 if not segments else pos, **rim})
                    clicks.clear()
                    if key == ord("n"):
                        continue
                    return {"segments": segments}
                return {**rim, "frame": pos}  # single rim, frame is just saved for reference
            elif key in (13, 10, ord(" ")) and not clicks and segments:
                return {"segments": segments}  # pressed n for the last segment, then enter
            elif key in (13, 10, ord(" ")) and not clicks and existing:
                return "keep"
    finally:
        cap.release()
        cv2.destroyWindow(win)


def click_clips(args, rims):
    """Per-clip rims (for edited videos whose framing changes between shots).
    Saved under rims["_clips"][clip_id]; these override the video's rim for that clip."""
    all_clips = sorted(f[:-4] for f in os.listdir(args.clip_dir) if f.endswith(".mp4"))
    wanted = args.clips or []
    # --clips can be full clip ids or just a video id (which means all of that video's clips)
    ids = [c for c in all_clips
           if not wanted or c in wanted or c.rsplit("_shot", 1)[0] in wanted]
    clip_rims = rims.setdefault("_clips", {})
    # start frames are needed to look up which camera segment a clip falls in, so the
    # "current rim" shown in blue is the same one the pipeline would use
    starts = {}
    lp = os.path.join(args.clip_dir, "labels.csv")
    if os.path.exists(lp):
        with open(lp, newline="") as f:
            starts = {r["clip_id"]: int(float((r.get("start_frame") or "0").strip() or 0))
                      for r in csv.DictReader(f)}
    todo = [c for c in ids if args.redo or c not in clip_rims]
    print(f"{len(todo)} clip(s) to check ({len(ids) - len(todo)} already have a clip rim). "
          f"Blue line = rim currently used: enter keeps it, two clicks replace it.")
    kept = 0
    for cid in todo:
        current = get_rim(rims, cid.rsplit("_shot", 1)[0], starts.get(cid, 0), cid)
        result = click_video(os.path.join(args.clip_dir, cid + ".mp4"), start_sec=0.0,
                             existing=current)
        if result == "quit":
            break
        if result == "keep":
            kept += 1
            continue
        if result == "skip":
            print(f"  skipped {cid}")
            continue
        # a single clip only needs one rim, so if segments were made anyway just take the last one
        if "segments" in result:
            result = result["segments"][-1]
        clip_rims[cid] = {k: result[k] for k in ("left", "right", "y")}
        # save after every clip so quitting halfway doesn't lose anything
        with open(args.out, "w") as f:
            json.dump(rims, f, indent=2)
        print(f"  {cid}: {clip_rims[cid]}")
    print(f"Kept the current rim for {kept} clip(s). Saved {args.out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sources", default="data/sources.csv")
    p.add_argument("--raw", default="raw_videos")
    p.add_argument("--out", default="data/rim_points.json")
    p.add_argument("--splits", default="dev,test")
    p.add_argument("--videos", nargs="*", help="specific video ids (default: from sources.csv)")
    p.add_argument("--redo", action="store_true", help="re-click videos already in the file")
    p.add_argument("--clip-dir", help="PER-CLIP mode: folder of clips (e.g. data/dev_clips)")
    p.add_argument("--clips", nargs="*", help="per-clip mode: clip ids, or video ids for all their clips")
    args = p.parse_args()

    rims = load_json(args.out)
    if args.clip_dir:
        return click_clips(args, rims)
    ids = args.videos or video_ids_from_sources(args.sources, args.splits.split(","))
    # "_clips" is the per-clip section, not a video, so never try to open it
    todo = [v for v in ids if (args.redo or v not in rims) and v != "_clips"]
    print(f"{len(todo)} video(s) to click ({len(ids) - len(todo)} already done)")

    for vid in todo:
        # some raw videos are iPhone .MOV files, use that if it exists, otherwise .mp4
        result = click_video(os.path.join(args.raw, vid + (".MOV" if os.path.exists(os.path.join(args.raw, vid + ".MOV")) else ".mp4")))
        if result == "quit":
            break
        if result == "skip":
            print(f"  skipped {vid}")
            continue
        rims[vid] = result
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(rims, f, indent=2)
        print(f"  {vid}: {result}")

    missing = [v for v in ids if v not in rims]
    print(f"Saved {args.out}. Still missing: {missing or 'none'}")


if __name__ == "__main__":
    main()
