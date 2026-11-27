"""
match_sources.py - works out which local video file came from which YouTube link by
comparing video lengths. Useful when the files were renamed and lost their YouTube ids.

Step 1 (online, about 3-5 s per link, lines are printed as they arrive):
    yt-dlp -a links.txt --cookies-from-browser firefox --skip-download \
      --print "%(id)s|%(webpage_url)s|%(duration)s|%(title)s" | tee data/yt_meta.txt

Step 2:
    python match_sources.py --meta data/yt_meta.txt --videos raw_videos --out data/sources_raw.txt

Output: lines "local_name|url|title" for make_sources.py. The local file name (e.g. test_01)
is used as the video_id, so nothing has to be renamed. Files without a confident match
(length off by more than --tol seconds, or two links about equally close) are printed
at the end to be checked by hand.
"""
import argparse
import glob
import os
import subprocess


def local_duration(path):
    # ask ffprobe for the length in seconds. returns None if it can't read the file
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
            # yt-dlp prints NA when it couldn't get a duration (private / removed video), skip those
            if len(parts) == 4 and parts[2] not in ("", "NA"):
                links.append({"url": parts[1], "dur": float(parts[2]), "title": parts[3]})

    # used = links that already got matched, so two files can't both claim the same link
    used, matched, unmatched = set(), [], []
    for path in sorted(glob.glob(os.path.join(args.videos, "*.mp4"))):
        name = os.path.splitext(os.path.basename(path))[0]
        dur = local_duration(path)
        if dur is None:
            unmatched.append((name, "could not read duration"))
            continue
        # every unused link sorted by how close its duration is to this file's
        cands = sorted(
            (abs(l["dur"] - dur), i) for i, l in enumerate(links) if i not in used
        )
        if not cands or cands[0][0] > args.tol:
            unmatched.append((name, f"{dur:.1f}s, no link within {args.tol}s"))
            continue
        # if the second-best link is almost as close, we can't tell them apart, so leave it for a human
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
