"""
Methods B1 / B2: YOLO ball detector. The same class serves both; only the weights differ.
    B1 (pretrained):  YoloDetector("yolo11n.pt")            -> COCO class 32 "sports ball"
    B2 (fine-tuned):  YoloDetector("training/weights/best.pt") -> your basketball class

The ball class is found by name in the model (e.g. "sports ball", "basketball"),
or set explicitly with ball_class=<id>.
"""
from typing import List, Optional

from .base import Detection, Detector


class YoloDetector(Detector):
    def __init__(self, weights: str, conf: float = 0.25, imgsz: int = 640,
                 ball_class: Optional[int] = None, name: Optional[str] = None,
                 device: Optional[str] = None):
        from ultralytics import YOLO  # imported here so classical-only runs don't need it

        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.name = name or "yolo"
        if ball_class is None:
            ball_class = self._find_ball_class()
        self.ball_class = ball_class

    def _find_ball_class(self) -> int:
        names = self.model.names  # {id: name}
        for preferred in ("sports ball", "basketball", "ball"):
            for i, n in names.items():
                if n.lower() == preferred:
                    return int(i)
        for i, n in names.items():
            if "ball" in n.lower() and "hoop" not in n.lower():
                return int(i)
        raise ValueError(f"No ball class found in model classes {names}; pass ball_class=")

    def detect_all(self, frame, max_candidates: int = 5) -> List[Detection]:
        """Up to max_candidates ball boxes above the confidence threshold, best first."""
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz,
                               classes=[self.ball_class], verbose=False,
                               device=self.device, max_det=max_candidates)[0]
        out = []
        for (x, y, w, h), c in zip(r.boxes.xywh.tolist(), r.boxes.conf.tolist()):
            out.append(Detection(x, y, (w + h) / 4.0, float(c)))
        return sorted(out, key=lambda d: -d.conf)[:max_candidates]

    def detect(self, frame) -> Optional[Detection]:
        c = self.detect_all(frame, 1)
        return c[0] if c else None
