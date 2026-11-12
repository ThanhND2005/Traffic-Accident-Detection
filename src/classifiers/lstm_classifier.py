"""
Trajectory Accident Classifier (Bidirectional LSTM with Temporal Soft Attention).
Classifies 15-dimensional kinematic feature sequences into accident probabilities.
"""

import os
from typing import Optional
import torch
import torch.nn as nn
import numpy as np


class TemporalAttention(nn.Module):
    """Cơ chế Self-Attention theo trục thời gian cho chuỗi đặc trưng."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False),
            nn.Softmax(dim=1),
        )

    def forward(self, rnn_outputs: torch.Tensor):
        # rnn_outputs: (Batch, Seq_Len, Hidden_Dim)
        weights = self.attn(rnn_outputs)  # (Batch, Seq_Len, 1)
        context = torch.sum(weights * rnn_outputs, dim=1)  # (Batch, Hidden_Dim)
        return context, weights


class TrajectoryAccidentClassifier(nn.Module):
    """
    Bidirectional LSTM with Attention Mechanism for Accident Prediction from Trajectory Sequences.
    """

    def __init__(
        self,
        input_dim: int = 15,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

        self.attention = TemporalAttention(hidden_dim * 2)

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    @property
    def classifier(self):
        return self.fc

    @classifier.setter
    def classifier(self, value):
        self.fc = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, input_dim)

        Returns:
            Tensor of shape (batch_size, 1) with values in [0, 1] representing accident probability.
        """
        lstm_out, _ = self.lstm(x)
        context, _ = self.attention(lstm_out)
        return self.fc(context)

    def predict_proba(self, sequence: np.ndarray, device: str = "cpu") -> float:
        """
        Inference on a single trajectory sequence.

        Args:
            sequence: (seq_len, input_dim) numpy array.
            device: 'cpu' or 'cuda'.

        Returns:
            float probability between 0.0 and 1.0.
        """
        self.eval()
        with torch.no_grad():
            tensor_seq = torch.from_numpy(sequence).float().unsqueeze(0).to(device)
            prob = self.forward(tensor_seq).item()
        return float(prob)

    def save_checkpoint(self, path: str):
        """Save model weights and architecture configuration."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "config": {
                    "input_dim": self.input_dim,
                    "hidden_dim": self.hidden_dim,
                    "num_layers": self.num_layers,
                    "dropout": self.dropout,
                },
                "input_dim": self.input_dim,
                "hidden_dim": self.hidden_dim,
            },
            path,
        )

    @classmethod
    def load_from_checkpoint(cls, path: str, device: str = "cpu") -> "TrajectoryAccidentClassifier":
        """Load model from saved checkpoint."""
        try:
            checkpoint = torch.load(path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(path, map_location=device)

        if isinstance(checkpoint, dict) and "config" in checkpoint:
            config = checkpoint["config"]
        elif isinstance(checkpoint, dict):
            config = {
                "input_dim": checkpoint.get("input_dim", 15),
                "hidden_dim": checkpoint.get("hidden_dim", 64),
                "num_layers": checkpoint.get("num_layers", 2),
            }
        else:
            config = {"input_dim": 15, "hidden_dim": 64, "num_layers": 2}

        model = cls(**config)
        state_dict = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint)) if isinstance(checkpoint, dict) else checkpoint

        # Map legacy keys if needed
        mapped_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("classifier."):
                mapped_state_dict[k.replace("classifier.", "fc.")] = v
            else:
                mapped_state_dict[k] = v

        model.load_state_dict(mapped_state_dict, strict=True)
        model.feature_schema = checkpoint.get("feature_schema")
        model.seq_len = checkpoint.get("seq_len", 30)

        model.to(device)
        model.eval()
        return model
