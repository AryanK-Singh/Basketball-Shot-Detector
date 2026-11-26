"""
Fix 2: net motion. A made shot makes the net swing; a miss usually leaves it still.

Per clip: motion(t) = mean absolute difference between consecutive (blurred, grey) frames
inside a box just below the rim (where the net hangs). Then:
    baseline  = median motion over the whole clip (camera noise, compression flicker)
    energy    = mean motion in a window around the rim crossing, divided by the baseline
                (if the rule found no crossing: the largest such window anywhere in the clip)
A high energy means "the net moved". Classical CV: frame differencing in a fixed region.

How it combines with the rule (config.yaml  net: mode):
    off      rule only
    confirm  a MADE call also needs net motion  (catches misses that drop in front of /
             behind the rim, which look like makes from behind or in front)
    rescue   a MISS because the ball was "never above rim" / "lost above rim" becomes MADE
             if the net moved  (catches makes the detector lost high up)
    both     confirm + rescue
The threshold is chosen on DEV clips with tools/tune_net.py, then frozen.
"""
import csv
import os

import cv2
import numpy as np

DEFAULTS = {
    "mode": "off",
    "threshold": 2.0,
    "pre_sec": 0.1,     # window starts this long before the crossing
    "post_sec": 0.8,    # ... and ends this long after it (the net keeps swinging)
    "x_pad": 0.1,       # net box: rim width + this much on each side (rim widths)
    "top": 0.15,        # net box from this far below the rim line ...
    "bottom": 1.0,      # ... to this far below it (rim widths)
}


def load_net_params(params=None):
    p = dict(DEFAULTS)
    try:
        from config import load_config
        p.update(load_config().get("net", {}) or {})
    except Exception:
        pass
    if params:
        p.update(params)
    if p["mode"] in (False, None, ""):  # YAML reads an unquoted  off  as false
        p["mode"] = "off"
    return p


def net_box(rim, shape, p):
    h, w = shape[:2]
    rw = max(1, rim["right"] - rim["left"])
    x0 = int(max(0, rim["left"] - p["x_pad"] * rw))
    x1 = int(min(w, rim["right"] + p["x_pad"] * rw))
    y0 = int(max(0, rim["y"] + p["top"] * rw))
    y1 = int(min(h, rim["y"] + p["bottom"] * rw))
    return x0, y0, x1, y1


def clip_motion(path, rim, p=None):
    """Motion inside the net box for every frame of a clip (first frame = 0)."""
    p = load_net_params(p)
    cap = cv2.VideoCapture(path)
    series, prev, box = [], None, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if box is None:
            box = net_box(rim, frame.shape, p)
        x0, y0, x1, y1 = box
        if x1 <= x0 or y1 <= y0:
            series.append(0.0)
            continue
        g = cv2.GaussianBlur(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (5, 5), 0)
        series.append(0.0 if prev is None else float(np.mean(cv2.absdiff(g, prev))))
        prev = g
    cap.release()
    return series


def save_series(path, series):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "motion"])
        w.writerows([i, f"{m:.4f}"] for i, m in enumerate(series))


def load_series(path):
    with open(path) as f:
        return [float(r["motion"]) for r in csv.DictReader(f)]


def net_energy(series, fps, crossing_frame=None, p=None):
    """Window motion / clip baseline. stride-free: series is per original clip frame."""
    p = load_net_params(p)
    if len(series) < 3:
        return 0.0
    base = float(np.median(series[1:])) + 1e-3
    pre, post = int(round(p["pre_sec"] * fps)), max(1, int(round(p["post_sec"] * fps)))
    if crossing_frame is not None:
        a, b = max(1, crossing_frame - pre), min(len(series), crossing_frame + post + 1)
        return float(np.mean(series[a:b])) / base if b > a else 0.0
    n = pre + post + 1
    arr = np.asarray(series[1:])
    if len(arr) <= n:
        return float(arr.mean()) / base
    windows = np.convolve(arr, np.ones(n) / n, mode="valid")
    return float(windows.max()) / base


RESCUABLE = ("never above rim", "lost above rim")


def combine(dec, energy, p=None):
    """Apply the net cue to a rule decision according to net: mode."""
    p = load_net_params(p)
    mode, moved = p["mode"], energy >= p["threshold"]
    if mode == "off":
        return dec
    out = dict(dec)
    if mode in ("confirm", "both") and dec["label"] == "made" and not moved:
        out.update(label="miss", reason=f"{dec['reason']}; but net still (energy {energy:.1f})")
    elif (mode in ("rescue", "both") and dec["label"] == "miss"
          and dec["reason"].startswith(RESCUABLE) and moved):
        out.update(label="made", reason=f"{dec['reason']}; but net moved (energy {energy:.1f})")
    return out
