"""
Automatic mode building blocks: find the rim and the shots without manual clicking or cutting.

  RimFinder        finds the rim with the fine-tuned YOLO's rim/hoop class, every few seconds,
                   and smooths it over time (so camera moves are followed, single bad frames ignored)
  find_attempts    splits a whole-video ball track into shot attempts
  rim_from_box     turns a rim bounding box into rim points {"left", "right", "y"}

Settings: config.yaml, section "auto".
"""
import bisect
import statistics

DEFAULTS = {
    "rim_conf": 0.3,          # min confidence for a rim detection
    "rim_every_sec": 2.0,     # how often to look for the rim
    "rim_smooth": 5,          # median over this many rim samples
    "rim_y_frac": 0.5,        # rim height inside the box: 0 = top edge, 0.5 = middle, 1 = bottom
    "min_above_sec": 0.08,    # ball must be above rim height at least this long to count as a shot
    "merge_gap_sec": 0.6,     # above-rim spells closer than this are one shot (e.g. a rim bounce)
    "pre_sec": 0.5,           # window kept before the ball rises above the rim
    "post_sec": 1.0,          # window kept after it drops below
    "near_rim_widths": 4.0,   # ball must come within this many rim widths (horizontally) of the rim
}


def load_auto_params(params=None):
    # start from the defaults above, then override with config.yaml (or with params if given,
    # which is handy for tuning scripts that want to try values without editing the yaml)
    p = dict(DEFAULTS)
    if params is None:
        try:
            from config import load_config
            p.update(load_config().get("auto", {}) or {})
        except Exception:
            pass  # no config.yaml (e.g. run from another folder), the defaults are fine
    else:
        p.update(params)
    return p


def rim_from_box(x1, y1, x2, y2, y_frac=0.5):
    # the rim box is an ellipse seen from the side, so its left/right edges are the rim edges.
    # the height is less obvious (front vs back of the rim), which is why y_frac is a setting
    return {"left": round(x1), "right": round(x2), "y": round(y1 + y_frac * (y2 - y1))}


class RimFinder:
    """Rim detections over time from a YOLO model that has a rim/hoop class."""

    def __init__(self, weights, params=None, imgsz=640, device=None, model=None):
        self.p = load_auto_params(params)
        # model can be passed in so we can reuse one that's already loaded instead of loading it twice
        if model is None:
            from ultralytics import YOLO
            model = YOLO(weights)
        self.model, self.imgsz, self.device = model, imgsz, device
        names = self.model.names
        # class names differ between datasets ("rim", "hoop", "basketball-hoop"...), so match loosely
        ids = [int(i) for i, n in names.items() if "rim" in n.lower() or "hoop" in n.lower()]
        if not ids:
            raise ValueError(f"No rim/hoop class in model classes {names}")
        self.rim_class = ids[0]
        self.samples = []  # (frame, rim dict)

    def detect(self, frame, frame_idx):
        r = self.model.predict(frame, conf=self.p["rim_conf"], imgsz=self.imgsz,
                               classes=[self.rim_class], verbose=False, device=self.device)[0]
        # there's only one hoop in our videos, so just keep the most confident box.
        # frames with no detection add nothing, and rim_at() falls back to the nearest sample
        if len(r.boxes):
            i = int(r.boxes.conf.argmax())
            x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
            self.samples.append((frame_idx, rim_from_box(x1, y1, x2, y2, self.p["rim_y_frac"])))

    def timeline(self):
        return smooth_rims(self.samples, self.p["rim_smooth"])


def smooth_rims(samples, window=5):
    """Median-smooth rim samples over time; returns [(frame, rim)] sorted by frame."""
    samples = sorted(samples, key=lambda s: s[0])
    out, h = [], window // 2
    # sliding median over neighbouring samples, done separately for left, right and y.
    # median instead of mean so one bad detection can't drag the rim off
    for i, (f, _) in enumerate(samples):
        win = [r for _, r in samples[max(0, i - h): i + h + 1]]
        out.append((f, {k: round(statistics.median(r[k] for r in win)) for k in ("left", "right", "y")}))
    return out


def rim_at(timeline, frame):
    """Rim from the sample nearest in time to `frame`."""
    if not timeline:
        return None
    frames = [f for f, _ in timeline]
    # binary search since this gets called for every frame of the video
    i = bisect.bisect_left(frames, frame)
    if i == 0:
        return timeline[0][1]
    if i == len(frames):
        return timeline[-1][1]
    before, after = timeline[i - 1], timeline[i]
    return before[1] if frame - before[0] <= after[0] - frame else after[1]


def find_attempts(track, rim_timeline, fps, params=None):
    """Split a whole-video track into shot attempts.

    A shot attempt = the ball above rim height for at least min_above_sec, near the rim
    horizontally; spells less than merge_gap_sec apart are merged (a ball bouncing on the rim
    goes above the rim twice). Returns [(start_frame, end_frame)] windows (inclusive), in
    track frame indices, each running from pre_sec before to post_sec after its spell.
    """
    p = load_auto_params(params)
    # all the settings are in seconds, convert them to frame counts (at least 1 frame)
    sec = lambda s: max(1, int(round(s * fps)))  # noqa: E731
    min_above, merge_gap, pre, post = (sec(p["min_above_sec"]), sec(p["merge_gap_sec"]),
                                       sec(p["pre_sec"]), sec(p["post_sec"]))
    # step 1: find "spells" = runs of consecutive frames where the ball is above rim height
    # (remember y goes down the image, so above means smaller y)
    spells, start = [], None
    for f, pt in enumerate(track):
        rim = rim_at(rim_timeline, f)
        above = pt is not None and rim is not None and pt[1] < rim["y"]
        if above and start is None:
            start = f
        elif not above and start is not None:
            spells.append([start, f - 1])
            start = None
    if start is not None:  # video ended while the ball was still up
        spells.append([start, len(track) - 1])
    # very short spells are usually a bad detection for a frame or two, not a real shot
    spells = [s for s in spells if s[1] - s[0] + 1 >= min_above]

    # step 2: glue spells together when they're close in time, so a ball bouncing on the rim
    # and going back up counts as one shot instead of two
    merged = []
    for s in spells:
        if merged and s[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = s[1]
        else:
            merged.append(list(s))

    # step 3: pad each spell with a bit of time before/after (so decide() sees the ball
    # coming down), and throw away ones where the ball was nowhere near the rim
    # (e.g. a high pass or someone tossing the ball up at the other side of the frame)
    attempts = []
    for k, (a, b) in enumerate(merged):
        ws, we = max(0, a - pre), min(len(track) - 1, b + post)
        if k + 1 < len(merged):
            we = min(we, merged[k + 1][0] - 1)  # never run into the next shot
        rim = rim_at(rim_timeline, (a + b) // 2)
        width = max(1, rim["right"] - rim["left"])
        centre = (rim["left"] + rim["right"]) / 2
        near = any(pt is not None and abs(pt[0] - centre) <= p["near_rim_widths"] * width
                   for pt in track[a: we + 1])
        if near:
            attempts.append((ws, we))
    return attempts
