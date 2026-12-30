"""Optional fixed-camera ROI + Pose concealment heuristic engine."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .pose_tracker import L_HIP, L_WRIST, R_HIP, R_WRIST, TrackObservation


def _point_in_poly(pt: Tuple[float, float], polygon: Sequence[Tuple[float, float]]) -> bool:
    if len(polygon) < 3:
        return False
    poly_np = np.array(polygon, dtype=np.float32)
    return cv2.pointPolygonTest(poly_np, (float(pt[0]), float(pt[1])), False) >= 0


@dataclass
class TrackHeuristicState:
    touched_shelf_at: Optional[float] = None
    visited_pos: bool = False
    conceal_events: int = 0


class ROITheftHeuristics:
    """Tracks shelf-reach -> pocket/waist concealment -> no-POS patterns when ROIs are configured.

    Returns a score in [0.0, 1.0] per track. If no ROIs are configured, returns 0.0 cleanly.
    """

    def __init__(self, roi_polygons: Optional[Dict[str, List[Tuple[float, float]]]] = None):
        self.rois = roi_polygons or {}
        self.states: Dict[int, TrackHeuristicState] = {}

    @property
    def enabled(self) -> bool:
        return "shelf" in self.rois and len(self.rois["shelf"]) >= 3

    def update(self, obs: TrackObservation, timestamp_sec: float) -> float:
        if not self.enabled:
            return 0.0

        st = self.states.setdefault(obs.track_id, TrackHeuristicState())
        kp = obs.keypoints
        x1, y1, x2, y2 = obs.bbox
        foot_pt = (0.5 * (x1 + x2), float(y2))
        bh = max(float(y2 - y1), 1.0)

        # Check POS visit
        if "pos" in self.rois and _point_in_poly(foot_pt, self.rois["pos"]):
            st.visited_pos = True

        # Check if either wrist reaches into the shelf ROI
        for w_idx in (L_WRIST, R_WRIST):
            if kp[w_idx, 2] > 0.25 and _point_in_poly((kp[w_idx, 0], kp[w_idx, 1]), self.rois["shelf"]):
                st.touched_shelf_at = timestamp_sec

        # Check rapid wrist-to-hip/pocket proximity within 4s of touching shelf
        score = 0.0
        if st.touched_shelf_at is not None and (timestamp_sec - st.touched_shelf_at) <= 4.0:
            for w_idx in (L_WRIST, R_WRIST):
                if kp[w_idx, 2] < 0.25:
                    continue
                for h_idx in (L_HIP, R_HIP):
                    if kp[h_idx, 2] < 0.25:
                        continue
                    dist = float(np.linalg.norm(kp[w_idx, :2] - kp[h_idx, :2])) / bh
                    if dist < 0.18:
                        st.conceal_events += 1
                        score = max(score, 0.75 if not st.visited_pos else 0.35)

        if st.conceal_events >= 2 and not st.visited_pos:
            score = max(score, 0.85)
        return score
