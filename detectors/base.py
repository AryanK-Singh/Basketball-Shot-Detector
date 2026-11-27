"""
Shared detector interface. Every method (classical, pretrained YOLO, fine-tuned YOLO)
implements this, so the tracker, make/miss logic and evaluation never need to know
which detector produced the detections.

Coordinates are always in original frame pixels (same as rim_points.json).
"""
from dataclasses import dataclass
from typing import List, Optional


# one ball candidate. every detector returns these, so the rest of the code doesn't care
# whether it came from colour thresholding or YOLO
@dataclass
class Detection:
    x: float      # ball centre, pixels
    y: float      # ball centre, pixels (y grows downward)
    r: float      # ball radius, pixels
    conf: float   # detector confidence / score in [0, 1]


class Detector:
    """Base class. Subclasses implement detect(); reset() if they keep state."""

    name = "base"

    def reset(self) -> None:
        """Called at the start of every clip (e.g. to clear a background model)."""

    def detect(self, frame) -> Optional[Detection]:
        """Return the single best ball detection in this BGR frame, or None."""
        raise NotImplementedError

    def detect_all(self, frame, max_candidates: int = 5) -> List[Detection]:
        """All plausible ball candidates in this frame, best first (default: just detect())."""
        # fallback for detectors that only ever find one thing; the real detectors override this
        d = self.detect(frame)
        return [d] if d is not None else []
