"""Shared loaders for the evaluation scripts (labels, sources, rims, detections)."""
import csv
import json
import os

METHODS = ["classical", "pretrained", "finetuned"]


def load_labels(clips_dir):
    """clip_id -> row of labels.csv (handles Windows line endings)."""
    path = os.path.join(clips_dir, "labels.csv")
    with open(path, newline="") as f:
        return {r["clip_id"]: {k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)}


def load_sources(path="data/sources.csv"):
    """video_id -> row of sources.csv (split, camera_angle, lighting, ...)."""
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["video_id"]: {k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)}


def load_rims(path="data/rim_points.json"):
    with open(path) as f:
        return json.load(f)


def video_of(clip_id):
    return clip_id.rsplit("_shot", 1)[0]


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def print_table(rows, cols):
    widths = {c: max(len(c), *(len(_fmt(r.get(c))) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(_fmt(r.get(c)).ljust(widths[c]) for c in cols))


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}"
    return "" if v is None else str(v)
