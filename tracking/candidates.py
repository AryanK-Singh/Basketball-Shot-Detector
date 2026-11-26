"""
Static filter: remove "ball" candidates that never move (ceiling lights, logos, a ball lying
on the floor). A ball in flight changes position every frame; a fixture is found at the same
spot frame after frame.

Method (per time window, default 10 s): put every candidate in a grid cell about half a ball
radius wide; a candidate is STATIC if candidates appear in its cell (or the 8 neighbouring
cells) in at least static_frac of the window's frames. Static candidates are removed.

Settings: config.yaml section "candidates".
"""
import statistics
from collections import defaultdict

DEFAULTS = {
    "max_candidates": 5,    # candidates saved per frame by run_detectors.py
    "static_filter": True,
    "static_frac": 0.3,     # present at the same spot in >= 30% of frames = static
    "window_sec": 10.0,     # judged per window (long videos in automatic mode)
}


def load_candidate_params(params=None):
    p = dict(DEFAULTS)
    try:
        from config import load_config
        p.update(load_config().get("candidates", {}) or {})
    except Exception:
        pass
    if params:
        p.update(params)
    return p


def remove_static(cands, fps, params=None):
    """cands: per-frame lists of Detection. Returns (kept, removed), both per-frame lists."""
    p = load_candidate_params(params)
    if not p["static_filter"]:
        return cands, [[] for _ in cands]
    radii = [d.r for fc in cands for d in fc]
    if not radii:
        return cands, [[] for _ in cands]
    cell = max(4.0, 0.5 * statistics.median(radii))
    win = max(1, int(round(p["window_sec"] * fps)))
    kept, removed = [], []
    for start in range(0, len(cands), win):
        chunk = cands[start:start + win]
        frames_in = defaultdict(set)  # cell -> frames with a candidate there
        for i, fc in enumerate(chunk):
            for d in fc:
                frames_in[(int(d.x // cell), int(d.y // cell))].add(i)
        need = max(3, p["static_frac"] * len(chunk))
        for i, fc in enumerate(chunk):
            k, r = [], []
            for d in fc:
                cx, cy = int(d.x // cell), int(d.y // cell)
                seen = set()
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        seen |= frames_in.get((cx + dx, cy + dy), set())
                (r if len(seen) >= need else k).append(d)
            kept.append(k)
            removed.append(r)
    return kept, removed
