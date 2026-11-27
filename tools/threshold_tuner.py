"""
threshold_tuner.py - sliders for the classical detector's thresholds, with the result
shown live on dev clips. "w" saves the current values into config.yaml (section classical).

Usage (repo root):
    python tools/threshold_tuner.py --clips data/dev_clips
    python tools/threshold_tuner.py --clips data/dev_clips/test_07_shot004.mp4

Windows:
    "tuner"     left: frame with candidates drawn on, right: one of the masks
                    green circle   chosen ball (best candidate)
                    yellow circle  passed the filters but not chosen
                    red circle     rejected by area or circularity, labelled area/circularity
    "controls"  one slider per threshold, changes apply straight away

Keys (with the "tuner" window focused):
    space   play / pause            d / a   next / previous frame
    n / p   next / previous clip    m       right panel: final mask -> colour -> motion
    w       write values to config.yaml      q   quit

The motion mask (MOG2) needs a few frames to learn the background, so after a jump or a
slider change the previous --warmup frames are replayed first. That way the mask matches
what a normal run would produce at that frame.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

# add the repo root to the import path so this script can use the top-level modules
# even though it lives inside tools/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import load_config, save_config  # noqa: E402
from detectors.classical import DEFAULTS, ClassicalDetector  # noqa: E402

# slider name -> (config key, max value, scale): config value = slider / scale
# (OpenCV sliders only do integers, so circularity 0-1 is shown as 0-100)
SLIDERS = [
    ("H low", "h_low", 179, 1),
    ("H high", "h_high", 179, 1),
    ("S low", "s_low", 255, 1),
    ("V low", "v_low", 255, 1),
    ("Area min", "area_min", 2000, 1),
    ("Area max", "area_max", 20000, 1),
    ("Circ min x100", "circ_min", 100, 100),
    ("Kernel", "kernel", 21, 1),
    ("Motion on", "use_motion", 1, 1),
    ("MOG2 var thr", "mog2_var_threshold", 100, 1),
]
MAX_W = 1600  # the side-by-side view gets shrunk to fit on screen
PANELS = ["mask", "colour", "motion"]


def read_params():
    out = {}
    for label, key, _, scale in SLIDERS:
        v = cv2.getTrackbarPos(label, "controls")
        out[key] = v / scale if scale != 1 else v
    out["mog2_history"] = DEFAULTS["mog2_history"]  # no slider for this one, just keep the default
    return out


def draw(frame, det, dbg, panel):
    vis = frame.copy()
    # every blob the detector looked at, ok = it passed the area/circularity filters
    for (x, y, r, area, circ, ok) in dbg["candidates"]:
        colour = (0, 255, 255) if ok else (0, 0, 255)
        cv2.circle(vis, (int(x), int(y)), max(int(r), 3), colour, 2)
        # for rejected blobs, print the numbers so you can see how far off the thresholds they are
        if not ok:
            cv2.putText(vis, f"{int(area)}/{circ:.2f}", (int(x) + 6, int(y) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
    if det is not None:
        cv2.circle(vis, (int(det.x), int(det.y)), max(int(det.r), 3) + 3, (0, 255, 0), 3)
    right = cv2.cvtColor(dbg[panel], cv2.COLOR_GRAY2BGR)
    both = np.hstack([vis, right])
    s = min(1.0, MAX_W / both.shape[1])
    return cv2.resize(both, None, fx=s, fy=s) if s < 1 else both


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", required=True, help="a clip .mp4 or a folder of clips (use DEV clips)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--warmup", type=int, default=30, help="frames replayed to warm up MOG2")
    args = p.parse_args()

    clips = ([args.clips] if args.clips.endswith(".mp4")
             else sorted(glob.glob(os.path.join(args.clips, "*.mp4"))))
    if not clips:
        raise SystemExit(f"No clips found in {args.clips}")
    cfg = load_config(args.config)
    # sliders start at whatever is in config.yaml right now (or the defaults if it's not set)
    start = dict(DEFAULTS)
    start.update(cfg.get("classical", {}))

    cv2.namedWindow("tuner", cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow("controls", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("controls", 500, 420)
    for label, key, vmax, scale in SLIDERS:
        # the callback does nothing on purpose, the main loop reads the slider values every frame
        cv2.createTrackbar(label, "controls", int(round(start[key] * scale)), vmax, lambda v: None)

    def open_clip(i):
        c = cv2.VideoCapture(clips[i])
        return c, int(c.get(cv2.CAP_PROP_FRAME_COUNT))

    ci, pos, playing, panel_i = 0, 0, False, 0
    cap, n_frames = open_clip(ci)
    detector = None
    det_state = None   # (clip, frame, params) the detector last processed
    cached = None      # (frame, det, dbg) for det_state

    while True:
        params = read_params()
        # only rerun the detector when the clip, frame or a slider actually changed,
        # otherwise just redraw the cached result (keeps the window responsive when paused)
        want = (ci, pos, tuple(sorted(params.items())))
        if want != det_state:
            # if we just moved to the next frame with the same settings, the detector's
            # background model is already up to date and we can keep going from here
            sequential = (det_state is not None and det_state[0] == ci
                          and det_state[2] == want[2] and pos == det_state[1] + 1)
            if not sequential:
                # rebuild and warm up MOG2 on the frames just before pos
                detector = ClassicalDetector(params)
                first = max(0, pos - args.warmup)
                cap.set(cv2.CAP_PROP_POS_FRAMES, first)
                for _ in range(first, pos):
                    ok, f = cap.read()
                    if ok:
                        detector.detect(f)
            ok, frame = cap.read()
            if not ok:  # past the end: stay on the last good frame
                playing = False
                if cached is None:
                    raise SystemExit(f"Cannot read {clips[ci]}")
                pos = det_state[1]
                continue
            det, dbg = detector.detect_debug(frame)
            det_state, cached = want, (frame, det, dbg)

        frame, det, dbg = cached
        img = draw(frame, det, dbg, PANELS[panel_i])
        info = (f"clip {ci + 1}/{len(clips)} {os.path.basename(clips[ci])}  frame {pos}/{n_frames}  "
                f"right: {PANELS[panel_i]}  ball: {'yes' if det else 'no'}")
        cv2.putText(img, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("tuner", img)

        key = cv2.waitKey(30 if playing else 50) & 0xFF
        if key == 255:  # 255 = no key pressed
            if playing:
                pos = min(pos + 1, n_frames - 1)
            continue
        if key == ord("q"):
            break
        elif key == ord(" "):
            playing = not playing
        elif key == ord("d"):
            pos = min(pos + 1, n_frames - 1)
        elif key == ord("a"):
            pos = max(pos - 1, 0)
        elif key == ord("m"):
            panel_i = (panel_i + 1) % len(PANELS)
        elif key in (ord("n"), ord("p")):
            ci = (ci + (1 if key == ord("n") else -1)) % len(clips)
            cap.release()
            cap, n_frames = open_clip(ci)
            pos, det_state, cached = 0, None, None
        elif key == ord("w"):
            # reload the config right before saving so we only replace the classical section
            # and don't undo anything that was changed in the file while the tuner was open
            cfg = load_config(args.config)
            cfg["classical"] = {k: (round(v, 2) if isinstance(v, float) else v)
                                for k, v in read_params().items()}
            save_config(cfg, args.config)
            print(f"Wrote to {args.config}: {cfg['classical']}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
