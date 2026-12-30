"""Zero-token pose-based explainability & suspect appearance tagging."""
from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


def explain_pose_window(window: np.ndarray) -> List[str]:
    """Map a (T, 71) normalized pose feature window to human-readable local cues (0 tokens).

    Feature layout from src/pose_tracker.py:
      [0..33]  = 17 * (x, y) normalized keypoints
      [34..50] = 17 keypoint confidences
      [51..58] = 8 wrist distances: [lw-lh, lw-rh, lw-torso, lw-nose, rw-lh, rw-rh, rw-torso, rw-nose]
      [59]     = bbox aspect ratio (w/h)
      [60]     = torso lean (dx/scale)
      [61..70] = velocities: [lw_dx, lw_dy, rw_dx, rw_dy, le_dx, le_dy, re_dx, re_dy, tc_dx, tc_dy]
    """
    cues: List[str] = []
    if len(window) == 0:
        return ["insufficient_frames"]

    lw_lh = window[:, 51]
    lw_rh = window[:, 52]
    lw_torso = window[:, 53]
    rw_lh = window[:, 55]
    rw_rh = window[:, 56]
    rw_torso = window[:, 57]
    lean = window[:, 60]

    lw_speed = np.linalg.norm(window[:, 61:63], axis=1)
    rw_speed = np.linalg.norm(window[:, 63:65], axis=1)
    max_wrist_speed = float(max(np.max(lw_speed), np.max(rw_speed)))

    # 1. Wrist-to-hip/pocket proximity
    if float(np.min(np.minimum(lw_lh, lw_rh))) < 0.45:
        cues.append("left_hand_to_pocket_or_waist")
    if float(np.min(np.minimum(rw_lh, rw_rh))) < 0.45:
        cues.append("right_hand_to_pocket_or_waist")

    # 2. Wrist pulled tightly into torso/jacket
    if float(np.min(np.minimum(lw_torso, rw_torso))) < 0.35:
        cues.append("hand_tucked_into_torso")

    # 3. Sudden wrist snap / rapid retraction
    if max_wrist_speed > 0.45:
        cues.append(f"rapid_wrist_retraction(v={max_wrist_speed:.2f})")

    # 4. Forward/sideways hunch or shelf reach
    if float(np.max(np.abs(lean))) > 0.35:
        cues.append("torso_lean_or_hunch")

    return cues if cues else ["anomalous_sustained_pose_sequence"]


def _dominant_color_name(bgr_patch: np.ndarray) -> str:
    if bgr_patch is None or bgr_patch.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    med_v = float(np.median(v))
    med_s = float(np.median(s))

    if med_v < 55:
        return "black/dark"
    if med_s < 40:
        if med_v > 185:
            return "white/light"
        return "gray"

    # Chromatic median hue (OpenCV H is 0..179)
    chrom_h = h[s >= 40]
    med_h = float(np.median(chrom_h)) if chrom_h.size > 0 else float(np.median(h))
    if med_h < 10 or med_h >= 165:
        return "red"
    if med_h < 24:
        return "orange/brown"
    if med_h < 36:
        return "yellow"
    if med_h < 82:
        return "green"
    if med_h < 130:
        return "blue"
    return "purple/pink"


def describe_suspect_clothing(person_crop: np.ndarray) -> Tuple[str, str]:
    """Return (upper_color, lower_color) from a person crop for zero-token suspect attribution."""
    if person_crop is None or person_crop.size == 0:
        return ("unknown", "unknown")
    h, w = person_crop.shape[:2]
    x1, x2 = int(w * 0.25), max(int(w * 0.75), int(w * 0.25) + 1)
    upper = person_crop[int(h * 0.18) : max(int(h * 0.50), int(h * 0.18) + 1), x1:x2]
    lower = person_crop[int(h * 0.52) : max(int(h * 0.85), int(h * 0.52) + 1), x1:x2]
    return (_dominant_color_name(upper), _dominant_color_name(lower))
