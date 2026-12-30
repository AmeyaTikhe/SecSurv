"""Generalized VadCLIP Stage 1 Scorer (OpenCLIP ViT-B-32 + 250 KB ONNX Head + Auto-CLAHE)."""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Deque, Optional

import cv2
import numpy as np
import onnxruntime as ort
import open_clip
import torch
from PIL import Image

from .enhance import enhance_low_light


class VadCLIPScorer:
    """Zero-token semantic Stage 1 anomaly scorer (0.797 unseen-store ROC-AUC on DCSASS)."""

    def __init__(self, onnx_path: Path, seq_len: int = 12):
        self.seq_len = seq_len
        self.session: Optional[ort.InferenceSession] = None
        self.clip_model = None
        self.preprocess = None
        self._ring: Deque[np.ndarray] = deque(maxlen=seq_len)

        if onnx_path.exists():
            avail = ort.get_available_providers()
            provs = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail] or ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(onnx_path), providers=provs)
            self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="openai", device="cpu"
            )
            self.clip_model.eval()

    @property
    def ready(self) -> bool:
        return self.session is not None and self.clip_model is not None

    def reset(self) -> None:
        self._ring.clear()

    @torch.no_grad()
    def embed_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        fr = enhance_low_light(frame_bgr)
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        t = self.preprocess(Image.fromarray(rgb)).unsqueeze(0)
        emb = self.clip_model.encode_image(t)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb[0].float().cpu().numpy()

    def push_and_score(self, frame_bgr: np.ndarray) -> float:
        """Embed one frame (~25ms CPU) and score the rolling 12-frame VadCLIP window."""
        if not self.ready:
            return 0.0
        self._ring.append(self.embed_frame(frame_bgr))
        if len(self._ring) < 4:
            return 0.0
        arr = np.stack(list(self._ring), axis=0)
        if len(arr) < self.seq_len:
            pad = np.repeat(arr[-1:], self.seq_len - len(arr), axis=0)
            arr = np.concatenate([arr, pad], axis=0)
        logit = float(self.session.run(["logit"], {"clip_seq": arr[None, :, :].astype(np.float32)})[0][0])
        return float(1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0))))
