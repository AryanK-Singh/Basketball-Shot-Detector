"""
classical.py - classical ball detector (no machine learning), the baseline that the two
YOLO detectors are compared against.

Per frame:
  1. Motion mask from background subtraction (MOG2)
  2. Colour mask: HSV threshold for the ball's orange
  3. mask = colour AND motion
  4. Morphological opening (remove specks) then closing (fill holes)
  5. Contours -> keep those within an area range and with circularity
     4*pi*A / P^2 >= circ_min (1.0 = perfect circle)
  6. Best candidate = highest circularity; centre/radius from the minimum enclosing circle

MOG2 learns the background over time, so it needs consecutive frames: reset() is called
at the start of every clip and frames are fed in order. The first few frames of a clip
have a weak motion mask while the model warms up.

All thresholds come from config.yaml (section "classical") and were tuned with
tools/threshold_tuner.py on dev clips.
"""
import math
from typing import Optional

import cv2
import numpy as np

from .base import Detection, Detector

DEFAULTS = {
    "h_low": 5,          # OpenCV hue is 0-179; basketball orange is roughly 5-25
    "h_high": 25,
    "s_low": 100,
    "v_low": 80,
    "area_min": 30,      # contour area in pixels (depends on video resolution)
    "area_max": 3000,
    "circ_min": 0.55,
    "kernel": 5,         # morphology kernel size (odd number)
    "use_motion": 1,     # 1 = AND with MOG2 motion mask, 0 = colour only
    "mog2_history": 200,
    "mog2_var_threshold": 25,
}


class ClassicalDetector(Detector):
    name = "classical"

    def __init__(self, params: Optional[dict] = None):
        self.p = dict(DEFAULTS)
        if params:
            # ignore any keys we don't know about, so an old/typo'd config entry can't break things
            self.p.update({k: v for k, v in params.items() if k in DEFAULTS})
        self.reset()

    def reset(self) -> None:
        # a fresh background model per clip, otherwise the previous clip's background
        # (different camera / framing) would leak into this one
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=int(self.p["mog2_history"]),
            varThreshold=float(self.p["mog2_var_threshold"]),
            detectShadows=True,  # shadows get marked separately (value 127) so we can drop them below
        )

    def detect(self, frame) -> Optional[Detection]:
        det, _ = self.detect_debug(frame)
        return det

    def detect_all(self, frame, max_candidates: int = 5):
        """Every blob that passed the area + roundness checks, roundest first."""
        _, dbg = self.detect_debug(frame)
        ok = [c for c in dbg["candidates"] if c[5]]  # c[5] = passed the filters
        ok.sort(key=lambda c: -c[4])  # c[4] = circularity, roundest first
        # circularity doubles as the "confidence". it can come out slightly over 1 because
        # of how pixel contours are measured, hence the min()
        return [Detection(float(x), float(y), float(r), float(min(circ, 1.0)))
                for x, y, r, _, circ, _ in ok[:max_candidates]]

    def detect_debug(self, frame):
        """Like detect(), but also returns the intermediate masks and all candidates
        (used by the threshold tuner)."""
        p = self.p
        # HSV makes colour thresholding much easier than BGR: hue is the "orange-ness",
        # and saturation/value cut out grey floors, white lines and dark shadows
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        colour = cv2.inRange(hsv, (int(p["h_low"]), int(p["s_low"]), int(p["v_low"])),
                             (int(p["h_high"]), 255, 255))

        # orange things that aren't moving (wooden floor, a jersey standing still, the backboard
        # padding...) get removed by AND-ing with the motion mask
        if int(p["use_motion"]):
            fg = self.bg.apply(frame)  # also updates the background model with this frame
            motion = np.where(fg == 255, 255, 0).astype(np.uint8)  # 127 = shadow, ignored
            mask = cv2.bitwise_and(colour, motion)
        else:
            # colour only: fill the motion mask with white so the debug view still has something to show
            motion = np.full(colour.shape, 255, np.uint8)
            mask = colour

        k = max(1, int(p["kernel"]) | 1)  # force odd
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        # opening (erode then dilate) wipes out small noise specks,
        # closing (dilate then erode) fills gaps inside the ball, like the black seams
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # RETR_EXTERNAL = outer outlines only, we don't care about holes inside a blob
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []  # (x, y, r, area, circ, accepted)
        best = None
        for c in contours:
            area = cv2.contourArea(c)
            perim = cv2.arcLength(c, True)
            if perim <= 0:
                continue
            # circle = 1.0, a square is about 0.785, long thin shapes (arms, lines) are close to 0
            circ = 4 * math.pi * area / (perim * perim)
            # smallest circle around the blob gives a centre and radius even if the blob is partly cut off
            (x, y), r = cv2.minEnclosingCircle(c)
            ok = p["area_min"] <= area <= p["area_max"] and circ >= p["circ_min"]
            # rejected blobs are kept too, the threshold tuner draws them in red
            candidates.append((x, y, r, area, circ, ok))
            if ok and (best is None or circ > best.conf):
                best = Detection(float(x), float(y), float(r), float(min(circ, 1.0)))

        debug = {"colour": colour, "motion": motion, "mask": mask, "candidates": candidates}
        return best, debug
