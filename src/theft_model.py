"""Compact Temporal 1D-CNN + BiGRU classifier for pose-based theft detection."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from .pose_tracker import FEATURE_DIM


class TheftPoseNet(nn.Module):
    """Lightweight temporal classifier (~90K params) over (B, T, F) pose windows."""

    def __init__(self, in_features: int = FEATURE_DIM, hidden_dim: int = 64, dropout: float = 0.25):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.gru(h)
        # Concatenate mean + max temporal pooling to catch short concealment bursts
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=-1)
        return self.head(pooled).squeeze(-1)


def export_to_onnx(model: TheftPoseNet, onnx_path: Path, window_size: int = 30) -> None:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, window_size, FEATURE_DIM, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        input_names=["pose_window"],
        output_names=["logit"],
        dynamic_axes={"pose_window": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


class TheftScorerONNX:
    """Fast edge inference wrapper using ONNXRuntime."""

    def __init__(self, onnx_path: Path, window_size: int = 30):
        self.window_size = window_size
        self.session: Optional[ort.InferenceSession] = None
        if onnx_path.exists():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            available = ort.get_available_providers()
            use_providers = [p for p in providers if p in available] or ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(onnx_path), providers=use_providers)

    @property
    def ready(self) -> bool:
        return self.session is not None

    def score_window(self, window: np.ndarray) -> float:
        """Score a (T, F) pose window and return theft probability in [0, 1]."""
        if self.session is None:
            return 0.0
        if len(window) < self.window_size:
            pad = np.repeat(window[-1:], self.window_size - len(window), axis=0)
            window = np.concatenate([window, pad], axis=0)
        elif len(window) > self.window_size:
            window = window[-self.window_size :]

        inp = window[None, :, :].astype(np.float32)
        logit = float(self.session.run(["logit"], {"pose_window": inp})[0][0])
        return float(1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0))))
