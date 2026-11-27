# Basketball Shot Detector

COMP 4102 (Computer Vision) final project, Aryan Kumar Singh and Vedant Dhawal.

Given a video of free throws from one fixed camera, decide for every shot whether it was **made or missed**.
We compare three ball detectors inside the same pipeline:

| Method | Detector |
|---|---|
| A `classical` | MOG2 motion mask + HSV orange mask + morphology + contour circularity |
| B1 `pretrained` | YOLO11n with COCO weights, class "sports ball" |
| B2 `finetuned` | YOLO11n fine-tuned on the public xsc basketball dataset (`training/weights/best.pt`) |

Each clip then goes through the same steps: static-candidate filter, Kalman tracker (optional RTS smoother),
and a made/miss rule (ball crosses rim height downward between the rim edges, checked by a descent test
and by motion of the net).

## Setup

```
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

All commands below run from the repo root. Every threshold and setting is in `config.yaml`.

## Data

| Path | Contents |
|---|---|
| `data/sources.csv` | Every video: split, camera angle, lighting, YouTube URL |
| `data/dev_clips/`, `data/test_clips/` | One `.mp4` per shot + `labels.csv` (clip, source video, frames, fps, made/miss) |
| `data/rim_points.json` | Rim left edge, right edge and height per video (or per clip) |
| `data/test_frames_gt/` | Hand-annotated ball boxes on test frames (Roboflow export), for detection accuracy |

**Splits.** Each video has one role for the whole project. Train: 01, 04, 05, 08, 09, 14, 15, 18 (not used
for evaluation). Dev: 06, 07, 17 (all tuning). Test: 02, 03, 10, 11, 13, Last (final results, run once with
settings frozen). Video 17 was moved from test to dev with `tools/move_video_split.py`.

Raw videos are not in the repo (see the URLs in `sources.csv`). The clips of video 17 are also not in the
repo, but its saved detections and net-motion files are, so the evaluation still runs on all dev clips.

## Run order

**1. Prepare data** (already done for the committed clips):

```
python dataset_tools/label_shots.py --video raw_videos/test_06.mp4 --out data/dev_clips   # cut + label shots
python tools/rim_clicker.py                                                               # click rim per video
python tools/check_rims.py --clips data/dev_clips                                         # check rim placement
```

**2. Tune on dev only:**

```
python tools/threshold_tuner.py --clips data/dev_clips        # classical HSV / size / circularity sliders
python run_detectors.py --method classical  --clips data/dev_clips
python run_detectors.py --method pretrained --clips data/dev_clips
python run_detectors.py --method finetuned  --clips data/dev_clips
python tools/compute_net_motion.py --clips data/dev_clips
python tools/tune_net.py --clips data/dev_clips --method finetuned --descent
python evaluation/eval_shots.py --clips data/dev_clips --investigate
python tools/debug_viewer.py --clips data/dev_clips --method finetuned --only-wrong
```

**3. Final test run** (once, with `config.yaml` frozen):

```
python run_detectors.py --method classical  --clips data/test_clips
python run_detectors.py --method pretrained --clips data/test_clips
python run_detectors.py --method finetuned  --clips data/test_clips
python tools/compute_net_motion.py --clips data/test_clips
python evaluation/eval_shots.py --clips data/test_clips --investigate
python evaluation/eval_detection.py --gt data/test_frames_gt --clips data/test_clips
```

## Outputs

| Path | Contents |
|---|---|
| `results/detections/<method>/<clip>.csv` | Per-frame ball candidates `frame,x,y,r,conf`; `_timing.csv` = speed |
| `results/net_motion/<clip folder>/` | Net motion per frame |
| `results/shots_<clip folder>/` | `summary.csv` (per method, tracker on/off, frame rate), `breakdown.csv` (by angle, lighting, video), `per_clip.csv` |
| `results/detection/` | Detection precision / recall against the hand-annotated test frames |

`--investigate` adds the ablations: Kalman tracker off, and every 2nd / 4th frame. The report's main results use
the filter alone (`tracker: smooth: false`); set `smooth: true` in `config.yaml` for the RTS smoother extension (Table 4).

## Automatic mode

For a whole unedited video, with no cutting, labelling or rim clicking (finds the rim with B2's rim class):

```
python analyze_video.py --video raw_videos/own_01.mp4 --method finetuned
```

Writes `results/auto/<video>/` (shots, shooting percentage, annotated video). Known issue: on continuous
footage a miss that bounces back up near the rim can be counted as two attempts. Automatic mode is not part
of the reported evaluation.

## Code layout

```
detectors/      base.py (Detection, Detector), classical.py, yolo_detector.py, io.py
tracking/       candidates.py (static filter), kalman.py (Kalman filter + RTS smoother)
shot_logic.py   made/miss rule          net_motion.py   net-motion cue        rim.py   rim lookup
run_detectors.py, analyze_video.py, auto.py, config.py
evaluation/     eval_shots.py, eval_detection.py, eval_auto.py
tools/          rim_clicker, check_rims, threshold_tuner, compute_net_motion, tune_net, debug_viewer, ...
dataset_tools/  label_shots, extract_frames, prelabel, make_sources, match_sources
```

## Credits

YOLO11 (Ultralytics), COCO, OpenCV, the xsc basketball dataset, Roboflow, Google Colab.
