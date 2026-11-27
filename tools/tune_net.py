"""
tune_net.py - picks the net-motion mode and threshold using dev clips only (test clips
are kept out of tuning).

Usage (repo root, after compute_net_motion.py has been run on the dev clips):
    python tools/tune_net.py --clips data/dev_clips --method finetuned
    python tools/tune_net.py --clips data/dev_clips --method finetuned --descent

--descent turns on the descent check from shot_logic.py (verify_descent) for the base rule.

Printed output:
    net energy percentiles for real makes vs real misses (do the two separate?)
    balanced accuracy of the rule on its own
    for each mode (confirm / rescue / both): the threshold with the best balanced accuracy
The chosen mode and threshold go in config.yaml under net: and stay fixed for the test run.
"""
import argparse
import os
import sys

import numpy as np

# add the repo root to the import path so this script can use the top-level modules
# even though it lives inside tools/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation.common import load_labels, load_rims  # noqa: E402
from evaluation.eval_shots import evaluate, metrics  # noqa: E402
from net_motion import combine, load_net_params, load_series, net_energy  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", default="data/dev_clips")
    p.add_argument("--method", default="finetuned")
    p.add_argument("--detections", default="results/detections")
    p.add_argument("--rims", default="data/rim_points.json")
    p.add_argument("--descent", action="store_true", help="use the descent check after the crossing (verify_descent)")
    args = p.parse_args()

    labels, rims = load_labels(args.clips), load_rims(args.rims)
    net_dir = os.path.join("results", "net_motion", os.path.basename(os.path.normpath(args.clips)))
    net = load_net_params()
    # run the normal made/miss rule first with the net check turned off,
    # then we try adding the net check on top of those decisions below
    rows = evaluate(args.method, labels, rims, args.detections, rule={"verify_descent": args.descent},
                    net={"mode": "off"})
    if not rows:
        raise SystemExit("No detections - run run_detectors.py first.")
    # rule decision + net energy per clip (window at the rim crossing, as in evaluation)
    data = []
    for r in rows:
        sp = os.path.join(net_dir, r["clip_id"] + ".csv")
        if not os.path.exists(sp):
            raise SystemExit(f"Missing {sp}: run python tools/compute_net_motion.py --clips {args.clips}")
        fps = float(labels[r["clip_id"]].get("fps") or 60)  # needed to turn the window from seconds to frames
        data.append((r, net_energy(load_series(sp), fps, r["cross_frame"], net)))

    # quick look at whether net energy actually separates makes from misses.
    # if the two sets of percentiles overlap a lot, no threshold is going to help much
    made = [e for r, e in data if r["truth"] == "made"]
    miss = [e for r, e in data if r["truth"] == "miss"]
    q = lambda v: "  ".join(f"{np.percentile(v, x):.2f}" for x in (10, 25, 50, 75, 90)) if v else "-"  # noqa: E731
    print(f"net energy percentiles (10/25/50/75/90)\n  real makes : {q(made)}\n  real misses: {q(miss)}")
    print(f"\nrule alone ({'with' if args.descent else 'without'} descent check): "
          f"balanced acc {metrics(rows)['balanced_acc']:.3f}")

    # every energy value we actually saw is a possible threshold, so just try all of them
    # and keep the best one for each mode (brute force is fine, it's only a few hundred clips)
    cands = sorted({round(e, 2) for _, e in data})
    for mode in ("confirm", "rescue", "both"):
        best = None
        for t in cands:
            res = []
            for r, e in data:
                dec = combine({"label": r["pred"], "reason": r["reason"]}, e, {**net, "mode": mode, "threshold": t})
                res.append({"truth": r["truth"], "pred": dec["label"]})
            # balanced accuracy (average of made recall and miss recall) instead of plain accuracy,
            # since the number of makes and misses isn't equal and plain accuracy would favour the bigger one
            m = metrics(res)
            if best is None or m["balanced_acc"] > best[1]["balanced_acc"]:
                best = (t, m)
        t, m = best
        print(f"  {mode:8s} best threshold {t:6.2f}: balanced acc {m['balanced_acc']:.3f} "
              f"(made recall {m['made_recall']:.2f}, miss recall {m['miss_recall']:.2f})")
    print("\nSet the chosen mode and threshold in config.yaml (net: mode / threshold).")


if __name__ == "__main__":
    main()
