import os
import numpy as np
from PIL import Image
import cv2
import logging
from concurrent.futures import ThreadPoolExecutor
import agents.faces as faces
import agents.onnx_models as onnx_models
import config

logger = logging.getLogger(__name__)

# path to the quantized onnx model, its 83 MB in INT8
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model_onnx")
ONNX_MODEL_PATH = os.path.join(MODEL_DIR, "model_quantized.onnx")

# these have to match model_onnx/preprocessor_config.json, not the usual imagenet numbers
_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)

# smallest face in pixels (at 480p) that we count as a face
MIN_FACE_SIZE = 24

# the model is slow on the free server. on 35 clips 3 frames always landed on the same side of 0.5 as all 6
MAX_FACE_FRAMES = 3


# the model was trained on pictures of single faces. in a whole video frame the face is so small that it found 0 of 45
# fake faces, and a tight crop called half of the real videos fake. a square 2.5 times as big as the face with this cut-off
# found 43 of 44 fake faces, and 3 of 29 real practice clips with a face scored above it
CROP_SIZE = 2.5
CUT_OFF = 2.0


def face_crop(img_array):
    """a square around the biggest face, None if there is no face that is big enough"""
    found = faces.find_faces(img_array)
    if not found or found[0][0] < MIN_FACE_SIZE:
        return None
    size, points = found[0]
    h, w = img_array.shape[:2]
    half = min(CROP_SIZE * size / 2, h / 2, w / 2)
    x, y = points.mean(axis=0)
    x, y = min(max(x, half), w - half), min(max(y, half), h - half)  # stay inside the picture
    return img_array[int(y - half):int(y + half), int(x - half):int(x + half)]


def preprocess_frame(img_array):
    """
    gets an opencv frame ready for the ViT, resize to 224x224, BGR to RGB and normalize
    """
    rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    # the ViT wants 224x224
    pil_img = pil_img.resize((224, 224), Image.BILINEAR)

    # scale pixels to 0-1
    img_np = np.array(pil_img).astype(np.float32) / 255.0

    img_np = (img_np - _MEAN) / _STD

    # HWC to CHW because the model wants channels first
    img_np = np.transpose(img_np, (2, 0, 1))

    # add batch dimension so its (1, 3, 224, 224)
    return np.expand_dims(img_np, axis=0)


def run_onnx_inference(img_array, session):
    """
    runs the ViT on one face and returns the fake score, 0.0 is real, 1.0 is fake and 0.5 is exactly the cut-off
    """
    try:
        input_tensor = preprocess_frame(img_array)

        input_name = session.get_inputs()[0].name
        output = session.run(None, {input_name: input_tensor})
        logits = output[0][0]  # [real_logit, fake_logit]

        return float(1.0 / (1.0 + np.exp(CUT_OFF - (logits[1] - logits[0]))))

    except Exception as e:
        logger.warning(f"ONNX inference failed: {e}")
        return None


def calculate_heuristic_score(img_array, noise_var):
    """
    fallback if the onnx model isnt available, guesses a score from noise and edge sharpness
    """
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    base_score = 0.15

    # AI images tend to be too smooth. noise_var uses the same scale as tools.analyze_noise_pattern
    if noise_var < 0.00003:
        base_score += 0.35

    # blurry blending edges or weirdly sharp edges
    if laplacian_var < 80.0:
        base_score += 0.35
    elif laplacian_var > 600.0:
        base_score += 0.15

    # keep it between 0.05 and 0.95
    return min(max(base_score, 0.05), 0.95)


def _model_scores(crops):
    """face swap scores, None for a face that failed"""
    # faces run in parallel, one thread each
    def score_all(session):
        with ThreadPoolExecutor(max_workers=min(len(crops), 6, config.CPU_THREADS)) as pool:
            return list(pool.map(lambda crop: run_onnx_inference(crop, session), crops))
    return onnx_models.run_with_model(ONNX_MODEL_PATH, score_all)


def analyze_frames(frames):
    """checks all the frames for face swaps, frames without a face are left out"""
    if not frames:
        return 0.0, [], []

    found = [(f, face_crop(f["image"])) for f in frames]
    with_face = [(f, crop) for f, crop in found if crop is not None]
    if len(with_face) > MAX_FACE_FRAMES:  # the first, the middle and the last one with a face
        found = with_face = [with_face[0], with_face[len(with_face) // 2], with_face[-1]]
    scores = [None] * len(with_face)
    if with_face:
        try:
            scores = _model_scores([crop for _, crop in with_face])
        except Exception as e:
            # use the noise heuristic so the whole agent doesnt fail
            logger.warning(f"face-swap model unavailable, using heuristics: {e}")

    remaining = iter(scores)
    per_frame_results = []
    for f, crop in found:
        base = {"timestamp": f["timestamp"], "noise_variance": f.get("noise_variance", 0)}
        if crop is None:
            # the face swap model cant tell us anything about this frame
            per_frame_results.append({**base, "fake_confidence": 0.0, "label": "no_face", "face_found": False})
            continue
        score, source = next(remaining), "model"
        if score is None:
            score, source = calculate_heuristic_score(f["image"], f.get("noise_variance", 0)), "heuristic"
        per_frame_results.append({**base, "fake_confidence": round(score, 4), "label": "fake" if score > 0.5 else "real",
                                  "face_found": True, "source": source})

    # only count frames that actually got classified
    scored = [f for f in per_frame_results if f.get("face_found", True)]

    # average fake score
    if len(scored) > 0:
        total_score = sum(f["fake_confidence"] for f in scored)
        visual_score = total_score / len(scored)
    else:
        visual_score = 0.0

    # top 5 most suspicious frames
    sorted_frames = sorted(scored, key=lambda x: x["fake_confidence"], reverse=True)
    flagged = sorted_frames[:5]

    return round(visual_score, 4), flagged, per_frame_results


def used_heuristics_only(per_frame_results):
    """true if the model wasnt available and every frame used the noise heuristic"""
    scored = [f for f in per_frame_results if f.get("face_found", True)]
    return len(scored) > 0 and all(f.get("source") == "heuristic" for f in scored)


def no_faces_found(per_frame_results):
    """true if the model ran but didnt find a face in any frame"""
    return len(per_frame_results) > 0 and not any(f.get("face_found", True) for f in per_frame_results)
