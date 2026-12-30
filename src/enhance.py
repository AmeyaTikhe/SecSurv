"""Adaptive low-light CLAHE enhancement for dark/blurry legacy CCTV feeds (<1ms, 0 tokens)."""
from __future__ import annotations

import cv2
import numpy as np

_CLAHE = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))


def enhance_low_light(frame_bgr: np.ndarray, luma_threshold: float = 110.0) -> np.ndarray:
    """Apply LAB-space CLAHE contrast normalization ONLY when the CCTV frame is dark/low-contrast."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    if float(np.mean(l_chan)) >= luma_threshold:
        return frame_bgr
    l_enh = _CLAHE.apply(l_chan)
    return cv2.cvtColor(cv2.merge([l_enh, a_chan, b_chan]), cv2.COLOR_LAB2BGR)
