import os
import numpy as np
from PIL import Image
import cv2
import logging
from concurrent.futures import ThreadPoolExecutor
import agents.faces as faces
import agents.onnx_models as onnx_models
import agents.remote_detector as remote_detector
import config

logger = logging.getLogger(__name__)

# path to the quantized onnx model, its 83 MB in INT8
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model_onnx")
ONNX_MODEL_PATH = os.path.join(MODEL_DIR, "model_quantized.onnx")

# by default (and in prod) the face swap ViT runs from the local onnx file in model_onnx/
# if GEN_API_URL is set we send frames to the external service instead so the server doesnt load the model
FACESWAP_BACKEND = os.environ.get("FACESWAP_BACKEND", "remote" if remote_detector.GEN_API_URL else "local")

# these have to match model_onnx/preprocessor_config.json, not the usual imagenet numbers
_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)

# smallest face in pixels (at 480p) that we count as a face
MIN_FACE_SIZE = 24

# the model is slow on the free server. on 35 clips 3 frames always landed on the same side of 0.5 as all 6
MAX_FACE_FRAMES = 3


def frame_has_face(img_array):
    """
    true if theres at least one big enough face in the frame.
    we still classify the full frame, cropping to the face made real LFW photos come out ~90% fake
    """
    found = faces.find_faces(img_array)
    return bool(found) and found[0][0] >= MIN_FACE_SIZE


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
    runs the ViT on one frame and returns the fake score, 0.0 is real and 1.0 is fake
    """
    try:
        input_tensor = preprocess_frame(img_array)

        input_name = session.get_inputs()[0].name
        output = session.run(None, {input_name: input_tensor})
        logits = output[0][0]  # [real_logit, fake_logit]

        # softmax, subtract the max first so exp doesnt overflow
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / exp_logits.sum()

        # index 1 is the fake class
        fake_score = float(probs[1])
        return fake_score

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


def _model_scores(frames):
    """face swap scores from the hosted service or the local model, None for a frame that failed"""
    if FACESWAP_BACKEND == "remote":
        return remote_detector.post_frames("/faceswap", frames)

    # frames run in parallel, one thread each
    def score_all(session):
        with ThreadPoolExecutor(max_workers=min(len(frames), 6, config.CPU_THREADS)) as pool:
            return list(pool.map(lambda f: run_onnx_inference(f["image"], session), frames))
    return onnx_models.run_with_model(ONNX_MODEL_PATH, score_all)


def analyze_frames(frames):
    """checks all the frames for face swaps, frames without a face are left out"""
    if not frames:
        return 0.0, [], []

    has_face = [frame_has_face(f["image"]) for f in frames]
    if sum(has_face) > MAX_FACE_FRAMES:  # the first, the middle and the last one with a face
        with_face = [f for f, found in zip(frames, has_face) if found]
        frames = [with_face[0], with_face[len(with_face) // 2], with_face[-1]]
        has_face = [True] * MAX_FACE_FRAMES
    with_face = [f for f, found in zip(frames, has_face) if found]
    scores = [None] * len(with_face)
    if with_face:
        try:
            scores = _model_scores(with_face)
        except Exception as e:
            # use the noise heuristic so the whole agent doesnt fail
            logger.warning(f"face-swap model unavailable, using heuristics: {e}")

    remaining = iter(scores)
    per_frame_results = []
    for f, found in zip(frames, has_face):
        base = {"timestamp": f["timestamp"], "noise_variance": f.get("noise_variance", 0)}
        if not found:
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
