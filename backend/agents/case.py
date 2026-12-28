import cv2
import numpy as np
from PIL import Image

import agents.faces as faces
import agents.temporal_agent as temporal_agent

MIN_FACE_SIZE = 24  # smallest face in pixels (at 480p) that we count as a face


class Case:
    """everything the team has on one video. the tools below use it to look closer at something"""

    def __init__(self, frames, metadata, video_path=""):
        self.frames = frames
        self.metadata = metadata or {}
        self.provenance = self.metadata.get("provenance", {})
        self.video_path = video_path
        self.measuring = {}  # specialist name -> its measurement, still running in the background
        self.watching = None  # the first look at the whole video, also running in the background
        self.watch_usage = {}  # the model calls of that first look
        self.video_part = None  # the video for gemini, uploaded only once
        self.face_times = []
        for frame in frames:
            found = faces.find_faces(frame["image"])
            if found and found[0][0] >= MIN_FACE_SIZE:
                self.face_times.append(frame["timestamp"])

    @property
    def signed_as_ai(self):
        return bool(self.provenance.get("c2pa_ai_generated") and self.provenance.get("c2pa_signature_valid"))

    def nearest(self, timestamp):
        return min(self.frames, key=lambda f: abs(f["timestamp"] - timestamp))

    def facts(self):
        m = self.metadata
        return (
            f"{m.get('duration', 0)} s long, {m.get('width')}x{m.get('height')}, {m.get('fps')} fps, "
            f"{m.get('bitrate', 0) // 1000} kbit/s. Keyframes at {', '.join(str(f['timestamp']) for f in self.frames)} s. "
            f"Faces found at: {', '.join(map(str, self.face_times)) or 'none'}."
        )


def to_image(frame_bgr, max_side):
    h, w = frame_bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        frame_bgr = cv2.resize(frame_bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def _grid(images, columns, cell_width):
    """puts frames next to each other in one picture, saves a lot of tokens compared to sending each one"""
    h, w = images[0].shape[:2]
    size = (cell_width, max(1, round(h * cell_width / w)))
    cells = [cv2.resize(i, size, interpolation=cv2.INTER_AREA) for i in images]
    cells += [np.zeros_like(cells[0])] * (-len(cells) % columns)
    rows = [np.hstack(cells[i:i + columns]) for i in range(0, len(cells), columns)]
    return Image.fromarray(cv2.cvtColor(np.vstack(rows), cv2.COLOR_BGR2RGB))


def overview(case):
    return _grid([f["image"] for f in case.frames], 3, 400)


# ---- what each specialist sees first. they get different views so they dont all make the same mistake

def keyframes(case):
    return [part for f in case.frames for part in (f"Keyframe at {f['timestamp']} s", to_image(f["image"], 640))]


def face_views(case):
    times = case.face_times[:: max(1, len(case.face_times) // 3)][:3]
    return ["All keyframes", overview(case)] + [part for t in times for part in zoom_face(case, t, "")]


def motion_views(case):
    times = [f["timestamp"] for f in temporal_agent.spread(case.frames)]
    return ["All keyframes", overview(case)] + [part for t in times for part in consecutive_frames(case, t, "")]


# ---- tools. each one gets the case, a time and an area, and returns (text, picture or None)

AREAS = {"top-left": (0, 0), "top-right": (0, 0.5), "bottom-left": (0.5, 0), "bottom-right": (0.5, 0.5), "center": (0.25, 0.25)}


def _full_size(frame):
    return cv2.imdecode(frame["full_jpeg"], cv2.IMREAD_COLOR)


def zoom(case, timestamp, area):
    frame = case.nearest(timestamp)
    img = _full_size(frame)
    h, w = img.shape[:2]
    area = area if area in AREAS else "center"
    y, x = int(AREAS[area][0] * h), int(AREAS[area][1] * w)
    return f"{area} part of the frame at {frame['timestamp']} s in full resolution", to_image(img[y:y + h // 2, x:x + w // 2], 768)


def zoom_face(case, timestamp, area):
    if not case.face_times:
        return "There is no face in this video.", None
    frame = case.nearest(min(case.face_times, key=lambda t: abs(t - timestamp)))
    size, points = faces.find_faces(frame["image"])[0]
    img = _full_size(frame)
    scale = img.shape[0] / frame["image"].shape[0]
    cx, cy = points.mean(axis=0) * scale
    reach = 1.2 * size * scale  # shows the edge of the face, the hair and the neck too
    x1, y1 = max(0, int(cx - reach)), max(0, int(cy - reach))
    return f"biggest face at {frame['timestamp']} s in full resolution", to_image(img[y1:int(cy + reach), x1:int(cx + reach)], 640)


def consecutive_frames(case, timestamp, area):
    frame = case.nearest(timestamp)
    return (f"{len(frame['burst'])} frames right after each other, starting at {frame['timestamp']} s, left to right then down",
            _grid(frame["burst"], 4, 360))


def measure_motion(case, timestamp, area):
    frame = case.nearest(timestamp)
    r = temporal_agent.burst_flow(frame)
    if r is None:
        return f"Not enough movement at {frame['timestamp']} s to measure.", None
    return (f"Motion at {frame['timestamp']} s: the biggest jump between two frames is {r['spike_ratio']}x the usual movement "
            f"({'a sudden jump' if r['is_anomalous'] else 'steady'})."), None


def measure_noise(case, timestamp, area):
    frame = case.nearest(timestamp)
    return (f"Fine grain at {frame['timestamp']} s: {frame['noise_variance'] * 1e5:.1f}. Raw camera footage is often above 10 and "
            "very smooth pictures are below 3, but compression also removes grain, so this is only a weak hint."), None


TOOLS = {
    "zoom": (zoom, "zoom(timestamp, area): full resolution view of one part of a keyframe. area is top-left, top-right, bottom-left, bottom-right or center"),
    "zoom_face": (zoom_face, "zoom_face(timestamp): full resolution view of the biggest face"),
    "consecutive_frames": (consecutive_frames, "consecutive_frames(timestamp): 8 frames right after each other, shows warping, flicker or objects that change shape"),
    "measure_motion": (measure_motion, "measure_motion(timestamp): checks if the movement suddenly jumps"),
    "measure_noise": (measure_noise, "measure_noise(timestamp): how much fine camera grain there is"),
}
