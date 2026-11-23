"""
match_sources.py - recover which local video file came from which YouTube link,
by matching video durations. Use when files were renamed and lost their IDs.

Step 1 (online, ~3-5 s per link; you will see each line as it arrives):
    yt-dlp -a links.txt --cookies-from-browser firefox --skip-download \
      --print "%(id)s|%(webpage_url)s|%(duration)s|%(title)s" | tee data/yt_meta.txt

Step 2:
    python match_sources.py --meta data/yt_meta.txt --videos raw_videos --out data/sources_raw.txt

Writes lines "local_name|url|title" for make_sources.py, using the LOCAL file name
(e.g. test_01) as video_id so nothing needs renaming. Files with no confident match
(duration difference > --tol seconds, or two links equally close) are listed for you
to check by hand.
"""
import argparse
import glob
import os
import subprocess


def local_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        capture_output=True, text=True,
    ).stdout.strip()
    return float(out) if out else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--meta", required=True)
    p.add_argument("--videos", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tol", type=float, default=2.0, help="max duration difference in seconds")
    args = p.parse_args()

    links = []
    with open(args.meta, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("|", 3)
            if len(parts) == 4 and parts[2] not in ("", "NA"):
                links.append({"url": parts[1], "dur": float(parts[2]), "title": parts[3]})

    used, matched, unmatched = set(), [], []
    for path in sorted(glob.glob(os.path.join(args.videos, "*.mp4"))):
        name = os.path.splitext(os.path.basename(path))[0]
        dur = local_duration(path)
        if dur is None:
            unmatched.append((name, "could not read duration"))
            continue
        cands = sorted(
            (abs(l["dur"] - dur), i) for i, l in enumerate(links) if i not in used
        )
        if not cands or cands[0][0] > args.tol:
            unmatched.append((name, f"{dur:.1f}s, no link within {args.tol}s"))
            continue
        if len(cands) > 1 and cands[1][0] - cands[0][0] < 0.5:
            unmatched.append((name, f"{dur:.1f}s, ambiguous between two links"))
            continue
        i = cands[0][1]
        used.add(i)
        matched.append((name, links[i]["url"], links[i]["title"]))

    with open(args.out, "w", encoding="utf-8") as f:
        for name, url, title in matched:
            f.write(f"{name}|{url}|{title}\n")

    print(f"Matched {len(matched)} files -> {args.out}")
    for name, why in unmatched:
        print(f"  CHECK BY HAND: {name} ({why})")


if __name__ == "__main__":
    main()
