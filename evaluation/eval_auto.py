"""
Evaluate AUTOMATIC MODE against your labelled clips (no extra labelling needed).

Each labelled clip has start/end frames in its raw video, so we know where real shots are.
For every labelled shot we look for an automatically found shot that overlaps it in time:
    found          automatic mode found that shot
    accuracy       of the found shots, share called correctly (made/miss)
    end_to_end     share of all labelled shots both found AND called correctly
Auto shots that match no labelled clip are NOT counted as errors: you only labelled every
3rd make, so most of them are real, unlabelled makes.

Rim check: automatic rim vs your clicked rim points, at the middle of each labelled shot
(pixel differences in left edge, right edge and height).

Usage (after running analyze_video.py on the raw videos of those clips):
    python analyze_video.py --video raw_videos/test_02.mp4 raw_videos/test_03.mp4 ... --no-video
    python evaluation/eval_auto.py --clips data/test_clips --method finetuned
Outputs results/auto_eval_<clips>_<method>/summary.csv, per_shot.csv, rim_error.csv
"""
import argparse
import csv
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auto import rim_at  # noqa: E402
from evaluation.common import load_labels, load_rims, print_table, write_csv  # noqa: E402
from rim import get_rim  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", default="data/test_clips")
    p.add_argument("--method", default="finetuned")
    p.add_argument("--auto", default="results/auto")
    p.add_argument("--rim-tag", default="auto_rim", choices=["auto_rim", "manual_rim"])
    p.add_argument("--rims", default="data/rim_points.json")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    labels = load_labels(args.clips)
    manual = load_rims(args.rims) if os.path.exists(args.rims) else {}
    by_video = {}
    for cid, m in labels.items():
        by_video.setdefault(m["source_video"], []).append((cid, m))

    per_shot, rim_rows, summary = [], [], []
    for vid, clips in sorted(by_video.items()):
        d = os.path.join(args.auto, f"{vid}_{args.method}_{args.rim_tag}")
        if not os.path.exists(os.path.join(d, "shots.csv")):
            print(f"{vid}: no {d}/shots.csv - run analyze_video.py on raw_videos/{vid}.mp4 first")
            continue
        with open(os.path.join(d, "shots.csv")) as f:
            autos = [{k: v for k, v in r.items()} for r in csv.DictReader(f)]
        rims = json.load(open(os.path.join(d, "rims.json")))
        for cid, m in clips:
            s, e = int(float(m["start_frame"])), int(float(m["end_frame"]))
            best, best_ov = None, 0
            for a in autos:
                ov = min(e, int(a["end_frame"])) - max(s, int(a["start_frame"])) + 1
                if ov > best_ov:
                    best, best_ov = a, ov
            pred = best["result"] if best else "not found"
            per_shot.append({"video": vid, "clip_id": cid, "truth": m["label"], "pred": pred,
                             "found": int(best is not None), "correct": int(pred == m["label"]),
                             "auto_shot": best["shot"] if best else ""})
            if args.rim_tag == "auto_rim" and vid in manual:
                mid = (s + e) // 2
                a = rim_at([(f, r) for f, r in rims["timeline"]], mid // rims["stride"])
                g = get_rim(manual, vid, mid, cid)
                if a and g:
                    rim_rows.append({"video": vid, "clip_id": cid,
                                     "d_left": a["left"] - g["left"], "d_right": a["right"] - g["right"],
                                     "d_y": a["y"] - g["y"], "rim_width": g["right"] - g["left"]})

    def agg(rows, name):
        made = [r for r in rows if r["truth"] == "made"]
        miss = [r for r in rows if r["truth"] == "miss"]
        found = [r for r in rows if r["found"]]
        f = lambda rs, k: sum(r[k] for r in rs) / len(rs) if rs else float("nan")  # noqa: E731
        return {"group": name, "labelled_shots": len(rows), "found": f(rows, "found"),
                "found_made": f(made, "found"), "found_miss": f(miss, "found"),
                "accuracy_of_found": f(found, "correct"),
                "made_recall": f([r for r in made if r["found"]], "correct"),
                "miss_recall": f([r for r in miss if r["found"]], "correct"),
                "end_to_end": f(rows, "correct")}

    if per_shot:
        summary.append(agg(per_shot, "all"))
        for vid in sorted({r["video"] for r in per_shot}):
            summary.append(agg([r for r in per_shot if r["video"] == vid], vid))
    out = args.out or os.path.join("results", f"auto_eval_{os.path.basename(os.path.normpath(args.clips))}"
                                   f"_{args.method}_{args.rim_tag}")
    write_csv(os.path.join(out, "summary.csv"), summary)
    write_csv(os.path.join(out, "per_shot.csv"), per_shot)
    write_csv(os.path.join(out, "rim_error.csv"), rim_rows)
    if summary:
        print_table(summary, ["group", "labelled_shots", "found", "found_made", "found_miss",
                              "accuracy_of_found", "made_recall", "miss_recall", "end_to_end"])
    if rim_rows:
        med = lambda k: statistics.median(abs(r[k]) for r in rim_rows)  # noqa: E731
        print(f"\nAuto rim vs clicked rim (median abs. difference, px): left {med('d_left')}, "
              f"right {med('d_right')}, height {med('d_y')}  "
              f"(median rim width {statistics.median(r['rim_width'] for r in rim_rows)})")
    print(f"\nSaved {out}/summary.csv, per_shot.csv, rim_error.csv")


if __name__ == "__main__":
    main()
