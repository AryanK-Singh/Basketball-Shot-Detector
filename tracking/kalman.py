"""
Kalman tracker: turns per-frame detections (some missing, some wrong) into one ball path.

State (per frame, pixels):  [x, y, vx, vy, ay]
    x, y    ball centre
    vx, vy  velocity (pixels / frame)
    ay      vertical acceleration (gravity, learned from the data in pixels / frame^2,
            so no camera calibration is needed)

Each frame:
  1. PREDICT where the ball should be from its last position, velocity and gravity.
  2. If there is a detection, GATE it: accept only if it is plausibly the same ball
     (Mahalanobis distance from the prediction, which grows while the track is uncertain).
  3. UPDATE: blend prediction and accepted detection, weighted by their uncertainties.
  4. No (accepted) detection: COAST on the prediction for up to max_coast_sec, then the
     track is lost; the next detection starts a new track.

smooth=True (config tracker.smooth) adds a Rauch-Tung-Striebel (RTS) smoother: after the
forward pass, a backward pass corrects every frame using LATER detections too. Clips are
recorded, so this is allowed; it mainly fixes coasted frames (ball hidden in the net),
which the forward pass can only extrapolate from where the ball was heading before.

use_kalman=False returns the raw detections unchanged (the ablation baseline: no smoothing,
no gap filling, no outlier rejection).

Output per frame: (x, y, coasting) or None.  coasting=True means "predicted, not detected".
Settings come from config.yaml (section "tracker") unless passed in `params`.
"""
from typing import List, Optional, Tuple

import numpy as np

DEFAULTS = {
    "max_coast_sec": 0.2,     # how long to keep predicting without an accepted detection
    "gate_chi2": 16.0,        # Mahalanobis gate (squared); larger = accepts further detections
    "min_gate_radii": 2.0,    # always accept a detection within this many ball radii
    "meas_std": 4.0,          # detection position noise (pixels)
    "q_pos": 1.0,             # process noise (variance per frame) for position
    "q_vel": 4.0,             # ... velocity
    "q_acc": 0.05,            # ... gravity term
    "init_vel_std": 40.0,     # initial velocity uncertainty (pixels / frame)
    "smooth": False,          # RTS smoother: backward pass that also uses later detections
}

Point = Optional[Tuple[float, float, bool]]


def _load_params(params):
    p = dict(DEFAULTS)
    if params is None:
        try:
            from config import load_config
            p.update(load_config().get("tracker", {}) or {})
        except Exception:
            pass
    else:
        p.update(params)
    return p


class BallKalman:
    def __init__(self, x, y, p):
        self.p = p
        self.s = np.array([x, y, 0.0, 0.0, 0.0])
        v, m = p["init_vel_std"] ** 2, p["meas_std"] ** 2
        self.P = np.diag([m, m, v, v, 1.0])
        self.F = np.array([[1, 0, 1, 0, 0.0],
                           [0, 1, 0, 1, 0.5],
                           [0, 0, 1, 0, 0.0],
                           [0, 0, 0, 1, 1.0],
                           [0, 0, 0, 0, 1.0]])
        self.H = np.array([[1, 0, 0, 0, 0.0], [0, 1, 0, 0, 0.0]])
        self.Q = np.diag([p["q_pos"], p["q_pos"], p["q_vel"], p["q_vel"], p["q_acc"]])
        self.R = np.eye(2) * m

    def predict(self):
        self.s = self.F @ self.s
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.s[0], self.s[1]

    def gate(self, x, y, r):
        """True if detection (x, y) with radius r is plausibly this ball."""
        innov = np.array([x, y]) - self.H @ self.s
        if np.hypot(*innov) <= self.p["min_gate_radii"] * max(r, 1.0):
            return True
        S = self.H @ self.P @ self.H.T + self.R
        return float(innov @ np.linalg.solve(S, innov)) <= self.p["gate_chi2"]

    def update(self, x, y):
        innov = np.array([x, y]) - self.H @ self.s
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.s = self.s + K @ innov
        self.P = (np.eye(5) - K @ self.H) @ self.P


def track_clip(dets, fps: float, use_kalman: bool = True, params=None,
               static_params=None) -> List[Point]:
    """dets: per frame, a Detection, None, or a LIST of candidate Detections (best first).
    Static candidates (fixtures) are removed first (tracking/candidates.py).
    With the Kalman filter, the candidate nearest the prediction (inside the gate) is used;
    without it (ablation), the most confident remaining candidate.
    Returns (x, y, coasting) or None per frame."""
    from tracking.candidates import remove_static
    cands = [d if isinstance(d, list) else ([] if d is None else [d]) for d in dets]
    cands, _ = remove_static(cands, fps, static_params)
    if not use_kalman:
        return [(c[0].x, c[0].y, False) if c else None for c in cands]

    p = _load_params(params)
    max_coast = max(1, int(round(p["max_coast_sec"] * fps)))
    out: List[Point] = []
    hist = []   # per frame, for the smoother: (segment, s_pred, P_pred, s_filt, P_filt) or None
    seg = -1
    kf, misses = None, 0
    for fc in cands:
        if kf is None:
            if not fc:
                out.append(None)
                hist.append(None)
                continue
            d = fc[0]
            kf, misses = BallKalman(d.x, d.y, p), 0
            seg += 1
            hist.append((seg, kf.s.copy(), kf.P.copy(), kf.s.copy(), kf.P.copy()))
            out.append((d.x, d.y, False))
            continue

        px, py = kf.predict()
        s_pred, P_pred = kf.s.copy(), kf.P.copy()
        inside = [d for d in fc if kf.gate(d.x, d.y, d.r)]
        if inside:
            d = min(inside, key=lambda c: (c.x - px) ** 2 + (c.y - py) ** 2)
            kf.update(d.x, d.y)
            misses = 0
            hist.append((seg, s_pred, P_pred, kf.s.copy(), kf.P.copy()))
            out.append((float(kf.s[0]), float(kf.s[1]), False))
            continue

        misses += 1
        if misses > max_coast:
            # track lost: start again from the best candidate of this frame if there is one
            d = fc[0] if fc else None
            kf = BallKalman(d.x, d.y, p) if d is not None else None
            misses = 0
            if kf is not None:
                seg += 1
                hist.append((seg, kf.s.copy(), kf.P.copy(), kf.s.copy(), kf.P.copy()))
            else:
                hist.append(None)
            out.append((d.x, d.y, False) if d is not None else None)
        else:
            hist.append((seg, s_pred, P_pred, s_pred, P_pred))
            out.append((float(px), float(py), True))
    if p.get("smooth"):
        _rts_smooth(out, hist)
    return out


def _rts_smooth(out: List[Point], hist) -> None:
    """Rauch-Tung-Striebel smoother, in place: for each track segment, run backwards and
    correct each frame's position using the (already smoothed) frame after it.
        C_k   = P_filt_k F^T  P_pred_(k+1)^-1
        s_k^s = s_filt_k + C_k (s_(k+1)^s - s_pred_(k+1))
    Keeps the coasting flag, so shot_logic still knows which frames were not detected."""
    F = np.array([[1, 0, 1, 0, 0.0], [0, 1, 0, 1, 0.5], [0, 0, 1, 0, 0.0],
                  [0, 0, 0, 1, 1.0], [0, 0, 0, 0, 1.0]])
    segments = {}
    for i, h in enumerate(hist):
        if h is not None:
            segments.setdefault(h[0], []).append(i)
    for idx in segments.values():
        s_s, P_s = hist[idx[-1]][3], hist[idx[-1]][4]
        for k in range(len(idx) - 2, -1, -1):
            _, _, _, s_f, P_f = hist[idx[k]]
            _, s_p1, P_p1, _, _ = hist[idx[k + 1]]
            C = P_f @ F.T @ np.linalg.inv(P_p1)
            s_s = s_f + C @ (s_s - s_p1)
            P_s = P_f + C @ (P_s - P_p1) @ C.T
            i = idx[k]
            out[i] = (float(s_s[0]), float(s_s[1]), out[i][2])
