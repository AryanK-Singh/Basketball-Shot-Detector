"""
move_video_split.py - moves one video's clips from one split to another (e.g. test -> dev).
Meant for use before any test results have been looked at, so the test set stays clean.
Moves the .mp4 clips and their labels.csv rows, and updates the video's split in
data/sources.csv. Rim points and detections are keyed by video/clip id, so they don't change.

Usage (repo root):
    python tools/move_video_split.py --video test_17 --src data/test_clips --dst data/dev_clips --split dev
--dry-run only prints how many clips would move.
"""
import argparse
import csv
import os
import shutil


def read_rows(path):
    if not os.path.exists(path):  # destination folder might not have a labels.csv yet
        return None, []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def write_rows(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--split", required=True, help="new split name for sources.csv, e.g. dev")
    p.add_argument("--sources", default="data/sources.csv")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    fields, src_rows = read_rows(os.path.join(args.src, "labels.csv"))
    moving = [r for r in src_rows if (r.get("source_video") or "").strip() == args.video]
    if not moving:
        raise SystemExit(f"No clips of {args.video} in {args.src}/labels.csv")
    # read the destination too so we append to it instead of overwriting it
    dfields, dst_rows = read_rows(os.path.join(args.dst, "labels.csv"))
    print(f"Moving {len(moving)} clips of {args.video}: {args.src} -> {args.dst}")
    if args.dry_run:
        return  # stop before touching any files

    os.makedirs(args.dst, exist_ok=True)
    for r in moving:
        src = os.path.join(args.src, r["clip_id"].strip() + ".mp4")
        if os.path.exists(src):
            shutil.move(src, os.path.join(args.dst, os.path.basename(src)))
        else:
            # keep the labels in sync even if the video file is gone, so the csv files stay consistent
            print(f"  missing file {src} (label row moved anyway)")
    # rewrite source labels without the moved rows, and add them to the destination
    # (if the destination had no labels.csv yet, use the source's column names)
    write_rows(os.path.join(args.src, "labels.csv"), fields,
               [r for r in src_rows if r not in moving])
    write_rows(os.path.join(args.dst, "labels.csv"), dfields or fields, dst_rows + moving)

    with open(args.sources, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        sfields, srows = rd.fieldnames, list(rd)
    # also update sources.csv so the video is listed under its new split
    for r in srows:
        if r["video_id"] == args.video:
            r["split"] = args.split
    with open(args.sources, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sfields)
        w.writeheader()
        w.writerows(srows)
    print(f"Done. {args.video} is now '{args.split}' in {args.sources}.")


if __name__ == "__main__":
    main()
