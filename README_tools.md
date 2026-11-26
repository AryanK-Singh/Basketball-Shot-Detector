# Detector interface and helper tools

Copy these into your repo root (keep the folder structure). Run everything from the repo root
with the venv active. Needs `opencv-python`, `ultralytics`, `pyyaml` (installed with ultralytics).

```
config.py              load config.yaml, build a detector by method name
config.yaml            all thresholds and settings (classical, yolo, paths)
run_detectors.py       run one method over a clip folder, save per-frame detections
detectors/
  base.py              Detection(x, y, r, conf) + Detector interface
  io.py                save/load detections CSVs
  classical.py         Method A (MOG2 + HSV + morphology + contours + circularity)
  yolo_detector.py     Methods B1/B2 (same class, different weights)
analyze_video.py       AUTOMATIC MODE: any video -> shots, made/miss, %, annotated video
auto.py                auto rim detection + shot finding
rim.py                 rim lookup per clip (handles camera segments)
shot_logic.py          made/miss rule
tracking/kalman.py     Kalman tracker
evaluation/
  eval_shots.py        made/miss accuracy, Kalman on/off, frame rates, breakdowns
  eval_detection.py    detection precision/recall/F1 vs Roboflow annotations
  eval_auto.py         automatic mode vs your labelled clips (shots found, accuracy, rim error)
  common.py            shared loaders
tools/
  rim_clicker.py       click rim edges per video -> data/rim_points.json
  threshold_tuner.py   sliders for the classical thresholds, live on dev clips
  debug_viewer.py      play clips with detections, track, rim, decision; save failure frames
```

## Order of use

1. **Rim points** (once per dev/test video):
   `python tools/rim_clicker.py`
   Click the left rim edge, then the right rim edge, then press Enter. `d`/`a` move 1 s if the rim is hidden.

   **Check every clip's rim** (edited videos can cut or zoom between shots):
   `python tools/check_rims.py --clips data/dev_clips` -> results/rim_check/<video>.jpg grids.
   Fix wrong clips per clip, by hand or automatically (then check again):
   `python tools/rim_clicker.py --clip-dir data/dev_clips --clips test_06` (all clips of a video)
   `python tools/auto_rim_clips.py --clips data/dev_clips --videos test_06` (fine-tuned YOLO rim class)
   Per-clip rims are stored under "_clips" in rim_points.json and override the video's rim.

2. **Tune the classical detector** on dev clips only:
   `python tools/threshold_tuner.py --clips data/dev_clips`
   Adjust sliders until the green circle sits on the ball and little else passes; press `m` to see colour/motion masks; `n`/`p` to check several clips; `w` writes the values to config.yaml. Note the final values for the report.

3. **Save detections** for each method (dev first, then test once settings are frozen):
   ```
   python run_detectors.py --method classical  --clips data/dev_clips
   python run_detectors.py --method pretrained --clips data/dev_clips
   python run_detectors.py --method finetuned  --clips data/dev_clips   # after fine-tuning
   ```
   `finetuned` reads `training/weights/best.pt` (change in config.yaml). Speed per clip goes to `_timing.csv`.

4. **Debug** tracker and made/miss logic on dev clips:
   `python tools/debug_viewer.py --clips data/dev_clips --method pretrained`
   `--only-wrong` shows only clips the rule gets wrong; `s` saves a frame to results/failures/.

5. **Evaluate** (dev while developing, test once everything is frozen):
   ```
   python evaluation/eval_shots.py --clips data/dev_clips
   python evaluation/eval_shots.py --clips data/test_clips --investigate
   python evaluation/eval_detection.py --gt data/test_frames_gt --clips data/test_clips
   ```
   Results go to `results/shots_<folder>/` and `results/detection/` as CSV tables.

## Automatic mode (any video, no cutting / labelling / clicking)

```
python analyze_video.py --video raw_videos/own_01.mp4                 # fine-tuned YOLO, auto rim
python analyze_video.py --video raw_videos/*.mp4 --stride 2 --no-video  # faster, many videos
python analyze_video.py --video raw_videos/test_03.mp4 --rim-from data/rim_points.json
```
- Finds the rim with the fine-tuned model's rim/hoop class every `auto: rim_every_sec`
  (median-smoothed, so it follows camera moves), tracks the ball through the whole video,
  treats each rise above rim height near the rim as one shot (rim bounces merged), and applies
  the same made/miss rule.
- Output in `results/auto/<video>_<method>_<auto_rim|manual_rim>/`: `shots.csv`,
  `summary.json` (made, missed, percentage), `rims.json`, `annotated.mp4` (H.264).
- Ball detections are cached there; delete the `detections_*.csv` file if you change detector
  settings.
- Check `auto: rim_y_frac` first: open a few xsc images; if the rim boxes cover only the ring,
  0.5 (middle of the ring) is right; if they include the net, use about 0.1-0.15.
- Needs a fixed camera, the rim in view, and one ball in play at a time.

Measure it on your labelled test videos (no extra labelling):
```
python analyze_video.py --video raw_videos/test_02.mp4 raw_videos/test_03.mp4 ... --no-video
python evaluation/eval_auto.py --clips data/test_clips --method finetuned
```
Reports the share of labelled shots found, made/miss accuracy on them, end-to-end accuracy,
and the auto rim's pixel error against your clicked rim points.

## Tracker and made/miss rule

```
tracking/kalman.py     track_clip(dets, fps, use_kalman=True) -> (x, y, coasting) or None per frame
shot_logic.py          decide(track, rim, fps=60) -> {"label", "crossing", "frame", "reason"}
rim.py                 get_rim(rims, video_id, start_frame) -> rim for that clip (handles segments)
```
- **Tracker:** Kalman filter with state x, y, velocity and gravity (learned from the data, so no
  calibration). Predicts each frame, accepts a detection only if it is plausibly the same ball
  (gating), coasts on the prediction for up to `max_coast_sec` when the ball is missed, then
  restarts. `use_kalman=False` returns raw detections (the ablation).
- **Rule:** finds every point where the path comes DOWN through rim height, interpolates the x
  position at that moment, and calls it made if any crossing is between the rim edges.
  Miss reasons: never above rim / lost above rim / crossed outside rim.
- Settings for both are in `config.yaml` (`tracker`, `shot_logic`). Adjust them only while
  looking at DEV clips in the debug viewer, then freeze them.

## Ball candidates + static filter (config.yaml  candidates:)

- `run_detectors.py` saves up to `max_candidates` ball candidates per frame (not just the best).
  Rerun with `--redo` to replace older one-per-frame files (old files still load).
- The static filter removes candidates found at the same spot in >= `static_frac` of the
  frames (ceiling lights, logos, a ball lying on the floor) before tracking.
- The Kalman tracker then follows the candidate nearest its prediction; without Kalman
  (ablation) the most confident remaining candidate is used.
- Debug viewer: kept candidates blue (thick = most confident), removed ones grey with a cross.
- Detection evaluation scores the best remaining candidate and also reports
  `candidate_recall` (how often the real ball was among ANY candidate).

## Fixes for behind / front views (settings in config.yaml)

- **Fix 1, after-crossing check** (`shot_logic: verify_descent: true`): a rim crossing only
  counts if the ball then keeps falling through the net (descent_depth rim widths below,
  within descent_window_sec, inside the rim width + descent_margin). Bouncing back up or
  deflecting sideways = miss. Works on saved detections, no extra step.
- **Fix 2, net motion** (`net: mode`): frame differencing in a box under the rim.
  ```
  python tools/compute_net_motion.py --clips data/dev_clips        # once per clip folder
  python tools/tune_net.py --clips data/dev_clips --method finetuned --descent
  ```
  `tune_net.py` shows net motion for real makes vs misses and the best threshold per mode
  (confirm = a made call needs net motion; rescue = an untracked "never above / lost above
  rim" miss becomes made if the net moved; both). Put mode + threshold in config.yaml.
  Rerun compute_net_motion.py with --redo if rims change.
- Compare all variants in one table (also split by camera angle):
  `python evaluation/eval_shots.py --clips data/dev_clips --compare-rules`
- Automatic mode (analyze_video.py) uses fix 1 if enabled; net motion is clip-based only.

## Evaluation outputs

`evaluation/eval_shots.py`
- `summary.csv`: per method (and with `--investigate`, Kalman off and 1/2, 1/4 frame rate):
  accuracy, made recall, miss recall, balanced accuracy, confusion counts, plus the
  "always made" baseline.
- `breakdown.csv`: the main configuration split by camera angle, lighting and video.
- `per_clip.csv`: every clip's prediction and reason (use with `debug_viewer.py --only-wrong`).

`evaluation/eval_detection.py` (needs the Roboflow YOLOv8 export with `target_ball`)
- `summary.csv`: precision, recall, F1, missed / wrong place / false alarm counts, how many
  wrong detections were on a `background_ball`, mean centre error (px) and speed (fps).
- `by_video.csv`, `per_frame.csv`: the same per video / angle and per frame.
- A detection counts as correct if its centre is within one ball radius (`--tol`) of the
  annotated `target_ball` centre.

## Notes
- All coordinates are original-frame pixels (y grows downward), for detections and rim points alike.
- The classical detector misses the first few frames of each clip while MOG2 learns the background. Expected; the tracker starts once the ball is found.
- Use the same `conf` and `imgsz` for pretrained and fine-tuned, so only the weights differ.
