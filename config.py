"""Load config.yaml and build detectors from it."""
import yaml


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def save_config(cfg: dict, path: str = "config.yaml") -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def build_detector(method: str, cfg: dict):
    """method: 'classical', 'pretrained' or 'finetuned' (names match config.yaml)."""
    if method == "classical":
        from detectors.classical import ClassicalDetector
        return ClassicalDetector(cfg.get("classical", {}))
    from detectors.yolo_detector import YoloDetector
    ycfg = cfg.get("yolo", {})
    weights = ycfg["weights"][method]
    return YoloDetector(weights, conf=ycfg.get("conf", 0.25), imgsz=ycfg.get("imgsz", 640),
                        name=method, device=ycfg.get("device"))
