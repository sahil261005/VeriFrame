import os
import threading
import cv2
import numpy as np

# finds faces with YuNet, a 0.2 MB model that runs inside opencv. it replaced mediapipe, which uses more memory
# and got the version we pinned deleted from pypi. on our 50 test videos it found every face mediapipe found
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model_faces", "yunet.onnx")
MIN_CONFIDENCE = 0.6

_detector = None
_lock = threading.Lock()  # the detector remembers the image size between calls so only one thread can use it


def find_faces(img):
    """
    returns a list of (size, points) with the biggest face first. size is the shorter side of the face in pixels
    and points are the right eye, left eye, nose and both mouth corners as a 5x2 array
    """
    global _detector
    h, w = img.shape[:2]
    with _lock:
        if _detector is None:
            _detector = cv2.FaceDetectorYN.create(MODEL_PATH, "", (w, h), MIN_CONFIDENCE)
        _detector.setInputSize((w, h))
        rows = _detector.detect(img)[1]
    if rows is None:
        return []
    rows = sorted(rows, key=lambda r: r[2] * r[3], reverse=True)
    return [(float(min(r[2], r[3])), r[4:14].reshape(5, 2).astype(np.float64)) for r in rows]
