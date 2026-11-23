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
tools/
  rim_clicker.py       click rim edges per video -> data/rim_points.json
  threshold_tuner.py   sliders for the classical thresholds, live on dev clips
  debug_viewer.py      play clips with detections, track, rim, decision; save failure frames
```

## Order of use

1. **Rim points** (once per dev/test video):
   `python tools/rim_clicker.py`
   Click the left rim edge, then the right rim edge, then press Enter. `d`/`a` move 1 s if the rim is hidden.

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

## Notes
- All coordinates are original-frame pixels (y grows downward), for detections and rim points alike.
- The classical detector misses the first few frames of each clip while MOG2 learns the background. The tracker must start once the ball is found
- Use the same `conf` and `imgsz` for pretrained and fine-tuned, so only the weights differ.
