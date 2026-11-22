"""
label_shots.py - cut a long basketball video into one clip per shot and label each made/miss.

Usage:
    python label_shots.py --video raw_videos/practice1.mp4 --out data/test_clips

Keys (click the video window first):
    space   play / pause
    d / a   step forward / back 1 frame
    l / j   jump forward / back 30 frames
    s       mark shot START (just before release)
    e       mark shot END (after ball passes/leaves the rim)
    m       save marked clip as MADE
    x       save marked clip as MISS
    c       clear marks
    q       quit

Each saved clip goes to <out>/<video>_shotNNN.mp4 and a row is appended to <out>/labels.csv:
    clip_id, source_video, start_frame, end_frame, fps, label
"""
import argparse
import csv
import os

import cv2


def save_clip(cap, start, end, path, fps, size):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for _ in range(start, end + 1):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
    writer.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--out", default="data/test_clips")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "labels.csv")
    new_csv = not os.path.exists(csv_path)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    base = os.path.splitext(os.path.basename(args.video))[0]

    # continue numbering if this video was partly labelled before
    shot_idx = 0
    if not new_csv:
        with open(csv_path) as f:
            shot_idx = sum(1 for r in csv.DictReader(f) if r["source_video"] == base)

    pos, playing, start, end = 0, False, None, None
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, frame = cap.read()
        if not ok:
            pos = max(0, n_frames - 1)
            playing = False
            continue

        info = f"frame {pos}/{n_frames}  start={start}  end={end}  saved={shot_idx}"
        cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("label_shots", frame)

        key = cv2.waitKey(int(1000 / fps) if playing else 0) & 0xFF
        if playing and key == 255:  # no key pressed while playing
            pos = min(pos + 1, n_frames - 1)
            continue

        if key == ord("q"):
            break
        elif key == ord(" "):
            playing = not playing
        elif key == ord("d"):
            pos = min(pos + 1, n_frames - 1)
        elif key == ord("a"):
            pos = max(pos - 1, 0)
        elif key == ord("l"):
            pos = min(pos + 30, n_frames - 1)
        elif key == ord("j"):
            pos = max(pos - 30, 0)
        elif key == ord("s"):
            start = pos
        elif key == ord("e"):
            end = pos
        elif key == ord("c"):
            start = end = None
        elif key in (ord("m"), ord("x")):
            if start is None or end is None or end <= start:
                print("Mark a valid start (s) and end (e) first.")
                continue
            label = "made" if key == ord("m") else "miss"
            shot_idx += 1
            clip_id = f"{base}_shot{shot_idx:03d}"
            save_clip(cap, start, end, os.path.join(args.out, clip_id + ".mp4"), fps, size)
            with open(csv_path, "a", newline="") as f:
                w = csv.writer(f)
                if new_csv:
                    w.writerow(["clip_id", "source_video", "start_frame", "end_frame", "fps", "label"])
                    new_csv = False
                w.writerow([clip_id, base, start, end, round(fps, 2), label])
            print(f"Saved {clip_id} ({label})")
            start = end = None
            pos = min(pos + 1, n_frames - 1)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
