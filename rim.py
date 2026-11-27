"""
Look up the rim for a clip. rim_points.json entries come in three forms:

  single position (camera never moves):
    "test_03": {"left": 812, "right": 868, "y": 344, "frame": 300}

  several camera segments (camera moved during the video):
    "test_06": {"segments": [
        {"from_frame": 0,    "left": 520, "right": 610, "y": 210},
        {"from_frame": 5400, "left": 300, "right": 395, "y": 214}]}

  per-clip rims (edited videos with cuts / zooms), under the special key "_clips":
    "_clips": {"test_06_shot011": {"left": 1095, "right": 1190, "y": 255}, ...}

A per-clip rim, when present, wins. Otherwise a segment applies from its from_frame
(raw-video frame) until the next one starts, chosen by the clip's start_frame.
"""


def get_rim(rims: dict, video_id: str, frame: int = 0, clip_id: str = None):
    # a rim set for this exact clip beats anything set for the whole video
    if clip_id and clip_id in rims.get("_clips", {}):
        return rims["_clips"][clip_id]
    entry = rims.get(video_id)
    if entry is None:
        return None
    if "segments" not in entry:  # camera never moved, one rim for the whole video
        return entry
    # walk through the segments in order and keep the last one that started at or before this frame.
    # starting with the first segment means a frame before every from_frame still gets a rim
    chosen = entry["segments"][0]
    for seg in sorted(entry["segments"], key=lambda s: s["from_frame"]):
        if seg["from_frame"] <= frame:
            chosen = seg
    return chosen
