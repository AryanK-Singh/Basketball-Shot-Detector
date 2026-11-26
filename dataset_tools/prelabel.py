"""
prelabel.py - draft ball boxes with pretrained YOLO so you only correct them in Roboflow.

Usage:
    python prelabel.py --images data/frames_to_label --conf 0.15

Writes a YOLO-format .txt next to each image (class 0 = basketball) plus classes.txt.
Upload the folder (images + .txt + classes.txt) to Roboflow; it reads YOLO labels.

IMPORTANT: these are drafts from the COCO "sports ball" class. Check every frame in
Roboflow: fix wrong boxes, add missed balls, and draw hoop boxes (class 1) by hand.
Low conf on purpose: deleting a wrong box is faster than drawing a missing one.
"""
import argparse
import glob
import os

from ultralytics import YOLO

COCO_SPORTS_BALL = 32


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--conf", type=float, default=0.15)
    p.add_argument("--imgsz", type=int, default=640,
                   help="inference size; 1280 finds small/distant balls much more often (slower)")
    args = p.parse_args()

    model = YOLO(args.weights)
    paths = sorted(glob.glob(os.path.join(args.images, "*.jpg")))
    with_ball = 0
    for path in paths:
        r = model.predict(path, conf=args.conf, imgsz=args.imgsz,
                          classes=[COCO_SPORTS_BALL], verbose=False)[0]
        lines = [
            f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
            for x, y, w, h in r.boxes.xywhn.tolist()
        ]
        with_ball += bool(lines)
        with open(os.path.splitext(path)[0] + ".txt", "w") as f:
            f.write("\n".join(lines))

    with open(os.path.join(args.images, "classes.txt"), "w") as f:
        f.write("basketball\nhoop\n")
    print(f"Pre-labelled {len(paths)} images; {with_ball} have at least one draft ball box.")


if __name__ == "__main__":
    main()