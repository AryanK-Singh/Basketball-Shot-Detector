"""
prelabel.py - draft ball boxes from the pretrained YOLO, so frames get corrected in
Roboflow instead of labelled from scratch.

Usage:
    python prelabel.py --images data/frames_to_label --conf 0.15
    (--imgsz 1280 finds small, far-away balls much more often, but is slower)

Writes a YOLO-format .txt next to each image (class 0 = basketball) and a classes.txt.
Roboflow reads this format directly when the folder (images + .txt + classes.txt) is uploaded.

The drafts come from COCO's "sports ball" class, so they still get checked frame by frame
in Roboflow: wrong boxes removed, missed balls added, and hoop boxes (class 1) drawn by hand.
Confidence is low on purpose, since deleting a wrong box is quicker than drawing a missing one.
"""
import argparse
import glob
import os

from ultralytics import YOLO

COCO_SPORTS_BALL = 32  # class id of "sports ball" in the COCO dataset the pretrained model was trained on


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
        # YOLO label format: class x_centre y_centre width height, all as fractions of the image size.
        # everything is written as class 0 (basketball), since COCO's class number means nothing here
        lines = [
            f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
            for x, y, w, h in r.boxes.xywhn.tolist()
        ]
        with_ball += bool(lines)
        # write a .txt even when it's empty, an empty file tells Roboflow "no objects" for that image
        with open(os.path.splitext(path)[0] + ".txt", "w") as f:
            f.write("\n".join(lines))

    # Roboflow uses this to name the classes (line 0 = class 0, line 1 = class 1)
    with open(os.path.join(args.images, "classes.txt"), "w") as f:
        f.write("basketball\nhoop\n")
    print(f"Pre-labelled {len(paths)} images; {with_ball} have at least one draft ball box.")


if __name__ == "__main__":
    main()