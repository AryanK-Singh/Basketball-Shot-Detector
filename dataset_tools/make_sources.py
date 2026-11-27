"""
make_sources.py - builds data/sources.csv from yt-dlp metadata.

Usage:
    yt-dlp -a links.txt --skip-download --print "%(id)s|%(webpage_url)s|%(title)s" > data/sources_raw.txt
    python make_sources.py --raw data/sources_raw.txt --out data/sources.csv

Columns: video_id, split, camera_angle, lighting, url, title
split, camera_angle and lighting start empty and are filled in by hand
(split = test or train; camera_angle e.g. side / behind; lighting e.g. indoor / outdoor / dim).
id and split come first so shell tools can read them even when a title contains commas.
"""
import argparse
import csv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    rows = []
    with open(args.raw, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.count("|") < 2:
                continue  # blank line or a yt-dlp error message, not a real entry
            # split at most twice so a "|" inside the title doesn't break it
            vid, url, title = line.split("|", 2)
            rows.append([vid, "", "", "", url, title])  # split / camera_angle / lighting get filled in by hand

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "split", "camera_angle", "lighting", "url", "title"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} videos to {args.out}. Now fill in split, camera_angle, lighting.")


if __name__ == "__main__":
    main()