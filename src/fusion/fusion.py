"""
Multi-Modal Accident Fusion Module.
Combines scores from the kinematic/motion branch (Rule-based or LSTM) and visual branch (X3D-S).
"""

import os
from typing import Optional
import torch
import torch.nn as nn


class AccidentFusion(nn.Module):
    """
    Late-fusion module for fusing kinematic motion anomaly scores with visual video classifier scores.
    Supports weighted score fusion and learnable 2-layer MLP fusion.
    """

    def __init__(
        self,
        method: str = "cascade",
        motion_weight: float = 0.6,
        visual_weight: float = 0.4,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.method = method  # "cascade", "weighted", or "mlp"
        if method not in {"cascade", "weighted", "mlp"}:
            raise ValueError(f"Unknown fusion method: {method}")
        self.is_trained = False
        self.motion_weight = nn.Parameter(torch.tensor(motion_weight), requires_grad=(method == "weighted"))
        self.visual_weight = nn.Parameter(torch.tensor(visual_weight), requires_grad=(method == "weighted"))

        self.fusion_mlp = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

        if weights_path and os.path.exists(weights_path):
            try:
                try:
                    state_dict = torch.load(weights_path, map_location=self.device, weights_only=False)
                except TypeError:
                    state_dict = torch.load(weights_path, map_location=self.device)
                if isinstance(state_dict, dict) and "state_dict" in state_dict:
                    state_dict = state_dict["state_dict"]
                elif isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                    state_dict = state_dict["model_state_dict"]
                self.load_state_dict(state_dict)
                self.is_trained = True
            except Exception as e:
                raise RuntimeError(f"Cannot load fusion checkpoint {weights_path}: {e}") from e
        elif weights_path:
            raise FileNotFoundError(weights_path)

        self.to(self.device)

    def forward(self, motion_score: torch.Tensor, visual_score: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            motion_score: Tensor of shape (batch, 1)
            visual_score: Tensor of shape (batch, 1)
        """
        if self.method == "weighted":
            total_w = torch.abs(self.motion_weight) + torch.abs(self.visual_weight) + 1e-6
            w_m = torch.abs(self.motion_weight) / total_w
            w_v = torch.abs(self.visual_weight) / total_w
            return w_m * motion_score + w_v * visual_score
        else:
            combined = torch.cat([motion_score, visual_score], dim=-1)
            return self.fusion_mlp(combined)

    def fuse(self, motion_score: float, visual_score: Optional[float] = None) -> float:
        """
        Inference fusion function for a single event.

        Args:
            motion_score: Kinematic confidence score [0.0, 1.0].
            visual_score: Optional visual confidence score [0.0, 1.0]. If None, returns motion score.

        Returns:
            Fused confidence score [0.0, 1.0].
        """
        if visual_score is None:
            # Cascade: Visual branch was not triggered
            return float(motion_score)

        if self.method == "cascade" or self.method == "weighted":
            mw = abs(float(self.motion_weight.detach()))
            vw = abs(float(self.visual_weight.detach()))
            norm = mw + vw + 1e-6
            fused = (mw * motion_score + vw * visual_score) / norm
            return float(fused)

        # MLP mode
        if not self.is_trained:
            raise RuntimeError("MLP inference requires a trained checkpoint")
        self.eval()
        with torch.no_grad():
            m_tensor = torch.tensor([[motion_score]], dtype=torch.float32, device=self.device)
            v_tensor = torch.tensor([[visual_score]], dtype=torch.float32, device=self.device)
            fused = self.forward(m_tensor, v_tensor).item()
        return float(fused)

    def save_checkpoint(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"state_dict": self.state_dict(), "method": self.method}, path)

    @classmethod
    def load_from_checkpoint(cls, path: str) -> "AccidentFusion":
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(method=checkpoint.get("method", "weighted"), weights_path=path)
        return model
