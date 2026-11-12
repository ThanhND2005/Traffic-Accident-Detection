"""Shared X3D architecture and preprocessing for training and inference."""
from pathlib import Path
import ssl
import cv2
import numpy as np
import torch
from torch import nn

VIDEO_SCHEMA = "x3d_scene_rgb_letterbox_v1"


def build_video_model(pretrained=False):
    # Import the model only; no torch.hub dependency on an unpinned GitHub branch.
    from pytorchvideo.models.hub import x3d_s
    if pretrained:
        orig_ctx = getattr(ssl, "_create_default_https_context", None)
        try:
            ssl._create_default_https_context = getattr(ssl, "_create_unverified_context", ssl.create_default_context)
            model = x3d_s(pretrained=True)
        finally:
            if orig_ctx is not None:
                ssl._create_default_https_context = orig_ctx
    else:
        model = x3d_s(pretrained=False)
    head = model.blocks[-1]
    head.proj = nn.Linear(head.proj.in_features, 1)
    head.activation = None  # BCEWithLogitsLoss; sigmoid is applied once at inference.
    head.pool.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
    return model


def resize_frame(frame, crop_size):
    """Preserve the whole scene, including small vehicles near the frame edges."""
    h, w = frame.shape[:2]
    scale = crop_size / max(h, w)
    resized = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
    canvas = np.full((crop_size, crop_size, 3), 114, dtype=np.uint8)
    top, left = (crop_size - resized.shape[0]) // 2, (crop_size - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas


def preprocess_frames(frames, num_frames=13, crop_size=182):
    if not frames:
        raise ValueError("Cannot classify an empty clip")
    indices = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
    array = np.stack([cv2.cvtColor(resize_frame(frames[i], crop_size), cv2.COLOR_BGR2RGB)
                      for i in indices]).astype(np.float32) / 255.0
    array = (array - 0.45) / 0.225
    return torch.from_numpy(array.transpose(3, 0, 1, 2).copy())


class VideoAccidentClassifier:
    def __init__(self, weights_path=None, device=None, num_frames=13, crop_size=182):
        if not weights_path or not Path(weights_path).is_file():
            raise FileNotFoundError("Visual inference requires a trained X3D checkpoint")
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
        if checkpoint.get("preprocess_schema") != VIDEO_SCHEMA:
            raise ValueError("Legacy/incompatible visual checkpoint: retrain with notebook 06")
        self.num_frames = checkpoint["num_frames"]
        self.crop_size = checkpoint["crop_size"]
        self.clip_seconds = checkpoint["clip_seconds"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_video_model(pretrained=False)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.to(self.device).eval()

    def preprocess_clip(self, frames):
        return preprocess_frames(frames, self.num_frames, self.crop_size).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def predict(self, frames):
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=str(self.device).startswith("cuda")):
            logits = self.model(self.preprocess_clip(frames))
        return float(torch.sigmoid(logits.float()).item())
