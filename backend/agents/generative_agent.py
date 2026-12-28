import os
import numpy as np
import cv2
import agents.onnx_models as onnx_models
import config

# detects videos that are fully AI generated, like sora, kling, runway or veo output.
# this is different from the face swap ViT in visual_agent, here we look at the whole picture.
# its our own model: a small ViT (22M params) fine tuned with knowledge distillation from a bigger detector and
# shrunk to int8, 23 MB. credits for the models its based on are in model_ai_video/CREDITS.txt
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model_ai_video", "model_quantized.onnx")

# the model outputs any number, higher means more AI. 6 of 88 real clips scored above this (44 validation clips, each
# clean and in low quality). those clips are separate from the 50 benchmark videos
CUT_OFF = 0.026

# same mean and std the model was trained with
_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def raw_output(crop_bgr, session):
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = ((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None]
    return float(session.run(None, {session.get_inputs()[0].name: x})[0].item())


def to_score(raw):
    """squeezes the output into 0-1 so that 0.5 is exactly the cut off. its a score, not a probability"""
    return float(1.0 / (1.0 + np.exp(CUT_OFF - raw)))


def analyze_frames(frames):
    """returns (video_score, per_frame_results)"""
    crops = [crop for f in frames for crop in f["detector_crops"]]
    # one after the other keeps memory low
    raw = onnx_models.run_with_model(
        MODEL_PATH, lambda session: [raw_output(c["image"], session) for c in crops], threads=config.CPU_THREADS
    )
    per_frame = [{"timestamp": c["timestamp"], "generated_probability": round(to_score(r), 4)} for c, r in zip(crops, raw)]
    return round(to_score(np.mean(raw)), 4), per_frame
