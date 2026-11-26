"""
Made/miss evaluation: run tracker + made/miss rule on saved detections, compare with labels.csv.

Usage (repo root, after run_detectors.py for each method):
    python evaluation/eval_shots.py --clips data/dev_clips                  # while developing
    python evaluation/eval_shots.py --clips data/test_clips                 # final results
    python evaluation/eval_shots.py --clips data/test_clips --investigate   # + Kalman off, frame rates

Outputs (in --out, default results/shots_<clips folder name>/):
    summary.csv     one row per configuration (method x kalman x frame rate) + "always made" baseline
    breakdown.csv   accuracy per method by camera angle, lighting and video (main configuration)
    per_clip.csv    every clip's prediction, reason and truth, for failure analysis

Metrics:
    accuracy       share of clips called correctly
    made_recall    share of real makes called made
    miss_recall    share of real misses called miss
    balanced_acc   mean of the two recalls (not fooled by the made/miss ratio)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detectors.io import load_candidates  # noqa: E402
from evaluation.common import (METHODS, load_labels, load_rims, load_sources,  # noqa: E402
                               print_table, video_of, write_csv)
from net_motion import combine, load_net_params, load_series, net_energy  # noqa: E402
from rim import get_rim  # noqa: E402
from shot_logic import decide, load_params  # noqa: E402
from tracking.kalman import track_clip  # noqa: E402


def evaluate(method, labels, rims, det_root, use_kalman=True, stride=1,
             rule=None, net=None, net_dir=None):
    """Returns per-clip rows for one configuration.
    rule: shot_logic settings (default: config.yaml); net: net settings (default: config.yaml)."""
    rule = load_params(rule)
    net = load_net_params(net)
    rows = []
    for clip_id, meta in sorted(labels.items()):
        path = os.path.join(det_root, method, clip_id + ".csv")
        if not os.path.exists(path):
            continue
        clip_fps = float(meta.get("fps") or 60)
        fps = clip_fps / stride
        dets = load_candidates(path)[::stride]
        rim = get_rim(rims, meta.get("source_video") or video_of(clip_id),
                      int(float(meta.get("start_frame") or 0)), clip_id)
        if rim is None:
            print(f"  no rim for {clip_id}, skipped")
            continue
        dec = decide(track_clip(dets, fps, use_kalman=use_kalman), rim, params=rule, fps=fps)
        cf = dec["frame"] * stride if dec["frame"] is not None else None  # in clip frames
        energy = None
        if net["mode"] != "off":
            sp = os.path.join(net_dir or "", clip_id + ".csv")
            if not os.path.exists(sp):
                raise SystemExit(f"No net motion for {clip_id} ({sp}). Run: python "
                                 f"tools/compute_net_motion.py --clips <this clip folder>")
            energy = net_energy(load_series(sp), clip_fps, cf, net)
            dec = combine(dec, energy, net)
        rows.append({"clip_id": clip_id, "video": meta.get("source_video") or video_of(clip_id),
                     "truth": meta["label"], "pred": dec["label"],
                     "correct": int(dec["label"] == meta["label"]), "reason": dec["reason"],
                     "net_energy": None if energy is None else round(energy, 2),
                     "cross_frame": cf,
                     "frames_with_detection": sum(bool(c) for c in dets), "frames": len(dets)})
    return rows


def metrics(rows):
    n = len(rows)
    made = [r for r in rows if r["truth"] == "made"]
    miss = [r for r in rows if r["truth"] == "miss"]
    pred_made = [r for r in rows if r["pred"] == "made"]
    tp = sum(r["pred"] == "made" for r in made)
    tn = sum(r["pred"] == "miss" for r in miss)
    mr = tp / len(made) if made else float("nan")
    xr = tn / len(miss) if miss else float("nan")
    return {"clips": n, "accuracy": (tp + tn) / n if n else float("nan"),
            "made_recall": mr, "miss_recall": xr, "balanced_acc": (mr + xr) / 2,
            "made_precision": tp / len(pred_made) if pred_made else float("nan"),
            "made->made": tp, "made->miss": len(made) - tp, "miss->miss": tn, "miss->made": len(miss) - tn}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", required=True)
    p.add_argument("--methods", nargs="*", default=METHODS)
    p.add_argument("--detections", default="results/detections")
    p.add_argument("--rims", default="data/rim_points.json")
    p.add_argument("--sources", default="data/sources.csv")
    p.add_argument("--investigate", action="store_true",
                   help="also run Kalman off and reduced frame rates (every 2nd / 4th frame)")
    p.add_argument("--compare-rules", action="store_true",
                   help="also compare rule variants: plain / +descent check / +net motion / both")
    p.add_argument("--net-dir", default=None,
                   help="net motion folder (default results/net_motion/<clip folder>)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    labels, rims, sources = load_labels(args.clips), load_rims(args.rims), load_sources(args.sources)
    folder = os.path.basename(os.path.normpath(args.clips))
    out = args.out or os.path.join("results", "shots_" + folder)
    net_dir = args.net_dir or os.path.join("results", "net_motion", folder)
    rule_cfg, net_cfg = load_params(), load_net_params()
    rule_name = ("descent" if rule_cfg["verify_descent"] else "plain") + \
                ("" if net_cfg["mode"] == "off" else f"+net:{net_cfg['mode']}")

    # (kalman, stride, rule overrides, net overrides, rule label)
    configs = [(True, 1, None, None, f"config ({rule_name})")]
    if args.investigate:
        configs += [(False, 1, None, None, "config"), (True, 2, None, None, "config"),
                    (True, 4, None, None, "config"), (False, 2, None, None, "config"),
                    (False, 4, None, None, "config")]
    if args.compare_rules:
        net_mode = net_cfg["mode"] if net_cfg["mode"] != "off" else "both"
        configs += [(True, 1, {"verify_descent": False}, {"mode": "off"}, "plain"),
                    (True, 1, {"verify_descent": True}, {"mode": "off"}, "+descent"),
                    (True, 1, {"verify_descent": False}, {"mode": net_mode}, f"+net:{net_mode}"),
                    (True, 1, {"verify_descent": True}, {"mode": net_mode}, f"+descent+net:{net_mode}")]

    summary, per_clip, breakdown = [], [], []
    truths = [r["label"] for r in labels.values()]
    made_share = truths.count("made") / len(truths)
    summary.append({"method": "always made (baseline)", "rule": "-", "kalman": "-", "fps_factor": "-",
                    "clips": len(truths), "accuracy": made_share, "made_recall": 1.0,
                    "miss_recall": 0.0, "balanced_acc": 0.5})
    for method in args.methods:
        for k, (use_kalman, stride, rule_o, net_o, rule_label) in enumerate(configs):
            rows = evaluate(method, labels, rims, args.detections, use_kalman, stride,
                            rule=rule_o, net=net_o, net_dir=net_dir)
            if not rows:
                print(f"{method}: no detections found in {args.detections}/{method} - run run_detectors.py")
                break
            tag = {"method": method, "rule": rule_label, "kalman": "on" if use_kalman else "off",
                   "fps_factor": f"1/{stride}"}
            summary.append({**tag, **metrics(rows)})
            per_clip += [{**tag, **r} for r in rows]
            if k == 0 or (args.compare_rules and stride == 1 and use_kalman and rule_o):
                for field in ("camera_angle", "lighting", "video"):
                    groups = {}
                    for r in rows:
                        key = r["video"] if field == "video" else sources.get(r["video"], {}).get(field, "?")
                        groups.setdefault(key, []).append(r)
                    for key, g in sorted(groups.items()):
                        breakdown.append({"method": method, "rule": rule_label, "by": field,
                                          "group": key, **metrics(g)})

    write_csv(os.path.join(out, "summary.csv"), summary)
    write_csv(os.path.join(out, "breakdown.csv"), breakdown)
    write_csv(os.path.join(out, "per_clip.csv"), per_clip)
    print_table(summary, ["method", "rule", "kalman", "fps_factor", "clips", "accuracy",
                          "made_recall", "miss_recall", "balanced_acc"])
    if args.compare_rules:
        print("\nBy camera angle (balanced accuracy):")
        angle_rows = [b for b in breakdown if b["by"] == "camera_angle" and b["rule"] != summary[1]["rule"]]
        print_table(angle_rows, ["method", "rule", "group", "clips", "made_recall", "miss_recall",
                                 "balanced_acc"])
    print(f"\nSaved {out}/summary.csv, breakdown.csv, per_clip.csv")


if __name__ == "__main__":
    main()
