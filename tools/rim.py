"""
Look up the rim for a clip. rim_points.json entries come in two forms:

  single position (camera never moves):
    "test_03": {"left": 812, "right": 868, "y": 344, "frame": 300}

  several camera segments (camera moved during the video):
    "test_06": {"segments": [
        {"from_frame": 0,    "left": 520, "right": 610, "y": 210},
        {"from_frame": 5400, "left": 300, "right": 395, "y": 214}]}

Each segment applies from its from_frame (raw-video frame) until the next segment starts.
A clip uses the segment containing its start_frame (from labels.csv).
"""


def get_rim(rims: dict, video_id: str, frame: int = 0):
    entry = rims.get(video_id)
    if entry is None:
        return None
    if "segments" not in entry:
        return entry
    chosen = entry["segments"][0]
    for seg in sorted(entry["segments"], key=lambda s: s["from_frame"]):
        if seg["from_frame"] <= frame:
            chosen = seg
    return chosen