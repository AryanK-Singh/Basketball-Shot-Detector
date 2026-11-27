"""
shot_logic.py - the made/miss rule: did the ball come down through rim height between
the two rim edges?

Input:
    track : output of tracking.kalman.track_clip, (x, y, coasting) or None per frame
    rim   : {"left": px, "right": px, "y": px} from rim_points.json (rim.get_rim)
Image y grows downward, so "above the rim" means y < rim["y"].

Steps:
  1. Collect the tracked points (frame, x, y).
  2. Find every downward crossing of rim height: a point above the rim followed by the
     next point at or below it, no more than max_gap_sec later.
  3. Interpolate the ball's x position at the moment it reached rim height.
  4. Made if any downward crossing lands between the rim edges (+/- rim_margin), else miss.
  5. Optional descent check (verify_descent): after the crossing the ball has to keep
     falling through the net, reaching descent_depth rim widths below the rim within
     descent_window_sec, staying within the rim width (+ descent_margin) and not bouncing
     back above it. If the ball disappears right after the crossing (hidden by the net),
     lost_counts_made decides.

Miss reasons:
    "never above rim"         ball never tracked above rim height
    "lost above rim"          tracked above the rim but never seen coming back down past it
    "crossed outside rim"     came down past rim height, but outside the edges
    "... bounced back up"     (descent check) went through the rim, then back up
    "... deflected sideways"  (descent check) went through the rim, then out to the side
Settings: config.yaml section "shot_logic", unless overridden with `params`.
"""

DEFAULTS = {
    "rim_margin": 0.0,      # widen (+) or narrow (-) the rim span, as a fraction of rim width
    "max_gap_sec": 0.25,    # longest gap between the two points around a crossing
    "rim_y_offset": 0.0,    # check the crossing this far below the rim, as a fraction of rim
                            # width (e.g. 0.3 = through the top of the net); same for all clips
    # optional descent check after the crossing (verify_descent)
    "verify_descent": False,
    "descent_depth": 0.5,       # ball must get this many rim widths below the rim line ...
    "descent_window_sec": 0.5,  # ... within this time after the crossing
    "descent_margin": 0.25,     # allowed sideways drift beyond the rim edges (rim widths)
    "bounce_tol": 0.15,         # back above the rim line by more than this = bounced
    "lost_counts_made": True,   # ball not seen after the crossing (in the net) = made
}


def load_params(params=None):
    """Defaults <- config.yaml shot_logic <- params (each later one wins)."""
    p = dict(DEFAULTS)
    try:
        from config import load_config
        p.update(load_config().get("shot_logic", {}) or {})
    except Exception:
        pass
    if params:
        p.update(params)
    return p


def _verify_descent(pts, fc, ry, rim, width, p, fps):
    """After a crossing at frame fc: does the ball keep falling through the net?"""
    window = max(1, int(round(p["descent_window_sec"] * fps)))
    # a bit wider than the rim, since the ball can drift sideways a little while going through the net
    lo = rim["left"] - p["descent_margin"] * width
    hi = rim["right"] + p["descent_margin"] * width
    after = [(f, x, y) for f, x, y in pts if fc < f <= fc + window]
    # go through the points after the crossing in time order. whichever happens first decides it:
    # going back up, going off to the side, or getting deep enough below the rim
    for _, x, y in after:
        if y < ry - p["bounce_tol"] * width:
            return False, "bounced back up"
        if not lo <= x <= hi:
            return False, "deflected sideways"
        if y >= ry + p["descent_depth"] * width:
            return True, "fell through the net"
    # nothing conclusive happened. usually the net is hiding the ball, so it's a setting
    return bool(p["lost_counts_made"]), "lost in the net"


def decide(track, rim, params=None, fps=60.0):
    """fps = frame rate of `track` (pass fps / stride when frames were skipped)."""
    p = load_params(params)
    max_gap = max(1, int(round(p["max_gap_sec"] * fps)))
    # keep only the frames where we actually have a ball position
    pts = [(i, t[0], t[1]) for i, t in enumerate(track) if t is not None]
    width = rim["right"] - rim["left"]
    # the height we test against. offsets and margins are in rim widths so they work the same
    # no matter how big the hoop looks in the video
    ry = rim["y"] + p.get("rim_y_offset", 0.0) * width
    lo, hi = rim["left"] - p["rim_margin"] * width, rim["right"] + p["rim_margin"] * width
    span = f"(rim {rim['left']}-{rim['right']})"

    if not any(y < ry for _, _, y in pts):
        return {"label": "miss", "crossing": None, "frame": None, "reason": "never above rim"}

    crossings = []  # (frame, x_at_rim)
    # look at each pair of consecutive points. a downward crossing is when the first one is above
    # the rim and the next is at/below it. if they're too far apart in time we don't trust the
    # straight line between them, so the gap limit skips those
    for (f0, x0, y0), (f1, x1, y1) in zip(pts, pts[1:]):
        if y0 < ry <= y1 and f1 - f0 <= max_gap:
            # linear interpolation: how far between the two points the ball hit rim height (0-1),
            # then use that to estimate the x position and (fractional) frame at that moment
            t = (ry - y0) / (y1 - y0)
            crossings.append((f0 + t * (f1 - f0), x0 + t * (x1 - x0)))

    if not crossings:
        return {"label": "miss", "crossing": None, "frame": None, "reason": "lost above rim"}

    # there can be more than one crossing (e.g. ball bounces on the rim and comes down again).
    # it's a make if any of the ones between the rim edges counts
    inside = [(f, x) for f, x in crossings if lo <= x <= hi]
    rejected = None  # remember the first rejected one so the miss reason can say why
    for f, x in inside:
        if not p["verify_descent"]:
            return {"label": "made", "crossing": (x, ry), "frame": int(round(f)),
                    "reason": f"down through rim at x={x:.0f} {span}"}
        ok, why = _verify_descent(pts, f, ry, rim, width, p, fps)
        if ok:
            return {"label": "made", "crossing": (x, ry), "frame": int(round(f)),
                    "reason": f"down through rim at x={x:.0f}, {why} {span}"}
        rejected = rejected or (f, x, why)
    if rejected:
        f, x, why = rejected
        return {"label": "miss", "crossing": (x, ry), "frame": int(round(f)),
                "reason": f"through rim at x={x:.0f} but {why} {span}"}
    # every crossing was outside the rim. report the one closest to the middle since
    # that's the most useful one to look at when checking a wrong call
    centre = (rim["left"] + rim["right"]) / 2
    f, x = min(crossings, key=lambda c: abs(c[1] - centre))
    return {"label": "miss", "crossing": (x, ry), "frame": int(round(f)),
            "reason": f"crossed outside rim at x={x:.0f} {span}"}
