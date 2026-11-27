"""
label_shots.py - cuts a long basketball video into one clip per shot and labels each one
made or miss.

Usage:
    python label_shots.py --video raw_videos/practice1.mp4 --out data/test_clips
    (--start-sec jumps past an intro, --every N changes how many makes are kept)

Keys (with the video window focused):
    space   play / pause
    d / a   1 frame forward / back
    l / j   30 frames forward / back
    L / J   10 seconds forward / back, for skipping filler
    ] / [   faster / slower playback while playing (x1, x2, x4, x8, x16)
    s       mark shot start (just before the release)
    e       mark shot end (after the ball passes or leaves the rim)
    m       save the marked clip as made
    x       save the marked clip as miss
    n       count a make without saving a clip (a skipped make)
    c       clear the start/end marks
    q       quit; progress is saved and the same command picks up where it left off

Sampling (default --every 3): every miss is saved, but only every 3rd make. The top line
shows the makes seen so far and whether the next make gets saved (m) or skipped (n).
Each make needs exactly one m or n so the count stays right.

Each saved clip goes to <out>/<video>_shotNNN.mp4, with a row appended to <out>/labels.csv:
    clip_id, source_video, start_frame, end_frame, fps, label
Progress (makes seen, last frame) is kept in <out>/.progress_<video>.json
"""
import argparse
import csv
import json
import os

import cv2


def save_clip(cap, start, end, path, fps, size):
    # copy frames start..end (inclusive) from the long video into a new clip file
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
    p.add_argument("--every", type=int, default=3, help="label every Nth make")
    p.add_argument("--start-sec", type=float, default=None,
                   help="jump to this time (seconds) on start, e.g. to skip an intro")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "labels.csv")
    new_csv = not os.path.exists(csv_path)  # if it's new we need to write the header row first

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

    prog_path = os.path.join(args.out, f".progress_{base}.json")
    makes_seen, pos = 0, 0
    if os.path.exists(prog_path):
        with open(prog_path) as f:
            saved = json.load(f)
        makes_seen, pos = saved.get("makes_seen", 0), saved.get("pos", 0)
        print(f"Resuming {base}: frame {pos}, {makes_seen} makes seen so far")

    # saved after every make/skip so quitting (or a crash) doesn't mess up the every-Nth-make count
    def save_progress():
        with open(prog_path, "w") as f:
            json.dump({"makes_seen": makes_seen, "pos": pos}, f)

    # --start-sec wins over the saved position if both are given
    if args.start_sec is not None:
        pos = min(int(args.start_sec * fps), n_frames - 1)

    big = int(fps * 10)  # J / L jump: 10 seconds
    speeds = [1, 2, 4, 8, 16]
    speed_i = 0
    playing, start, end = False, None, None
    decoder_pos = -1  # frame the decoder will return next; avoids slow seeks while playing
    last_pos, last_frame = None, None
    while True:
        if pos == last_pos:  # same frame as before (e.g. after s/e/n): no re-read
            frame = last_frame.copy()
        else:
            if pos != decoder_pos:
                cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ok, frame = cap.read()
            decoder_pos = pos + 1
            if not ok:
                # ran off the end of the video, go back to the last frame and pause
                pos = max(0, n_frames - 1)
                decoder_pos, last_pos = -1, None
                playing = False
                continue
            last_pos, last_frame = pos, frame.copy()

        secs = pos / fps
        info = (f"{int(secs // 60)}:{secs % 60:04.1f}  frame {pos}/{n_frames}  "
                f"speed x{speeds[speed_i]}  start={start}  end={end}  saved={shot_idx}")
        # we only keep every Nth make (otherwise makes would massively outnumber misses),
        # this tells you whether the next one is a keeper
        next_make = "LABEL it (m)" if (makes_seen + 1) % args.every == 0 else "SKIP it (n)"
        hint = f"makes seen={makes_seen}  next make: {next_make}  misses: always label (x)"
        cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, hint, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("label_shots", frame)

        # playing: wait about one frame's time; paused: block until a key is pressed
        key = cv2.waitKey(max(1, int(1000 / fps)) if playing else 0) & 0xFF
        if playing and key == 255:  # no key pressed while playing
            step = speeds[speed_i]
            for _ in range(step - 1):  # fast-forward: read and drop frames (faster than seeking)
                cap.grab()
            decoder_pos = pos + step
            pos = min(pos + step, n_frames - 1)
            continue

        if key == ord("q"):
            save_progress()
            break
        elif key == ord("n"):
            makes_seen += 1
            save_progress()
            print(f"Skipped make (makes seen: {makes_seen})")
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
        elif key == ord("L"):
            pos = min(pos + big, n_frames - 1)
        elif key == ord("J"):
            pos = max(pos - big, 0)
        elif key == ord("]"):
            speed_i = min(speed_i + 1, len(speeds) - 1)
        elif key == ord("["):
            speed_i = max(speed_i - 1, 0)
        elif key == ord("s"):
            start = pos
        elif key == ord("e"):
            end = pos
        elif key == ord("c"):
            start = end = None
        elif key in (ord("m"), ord("x")):
            # m = made, x = miss. both save the clip the same way, only the label is different
            if start is None or end is None or end <= start:
                print("Mark a valid start (s) and end (e) first.")
                continue
            label = "made" if key == ord("m") else "miss"
            shot_idx += 1
            clip_id = f"{base}_shot{shot_idx:03d}"
            save_clip(cap, start, end, os.path.join(args.out, clip_id + ".mp4"), fps, size)
            decoder_pos = -1  # save_clip moved the decoder
            # append (not rewrite) so earlier rows are never touched
            with open(csv_path, "a", newline="") as f:
                w = csv.writer(f)
                if new_csv:
                    w.writerow(["clip_id", "source_video", "start_frame", "end_frame", "fps", "label"])
                    new_csv = False
                w.writerow([clip_id, base, start, end, round(fps, 2), label])
            if label == "made":
                makes_seen += 1
            print(f"Saved {clip_id} ({label})  makes seen: {makes_seen}")
            # reset the marks for the next shot
            start = end = None
            pos = min(pos + 1, n_frames - 1)
            save_progress()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()