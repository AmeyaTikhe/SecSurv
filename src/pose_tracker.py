"""YOLO11-Pose + ByteTrack wrapper and camera-invariant pose feature extraction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from ultralytics import YOLO

# COCO 17 keypoint indices
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12

FEATURE_DIM = 71  # 34 norm xy + 17 conf + 10 geometry + 10 velocities


@dataclass
class TrackObservation:
    track_id: int
    bbox: np.ndarray        # shape (4,) [x1, y1, x2, y2]
    keypoints: np.ndarray   # shape (17, 3) [x, y, conf]
    det_conf: float


class PoseTracker:
    """Runs YOLO11-Pose with ByteTrack to produce persistent per-person pose tracks."""

    def __init__(self, model_name: str = "yolo11n-pose.pt", conf: float = 0.30, imgsz: int = 640):
        self.model = YOLO(model_name)
        self.conf = conf
        self.imgsz = imgsz

    def reset(self) -> None:
        """Reset ByteTrack state between independent video files."""
        if hasattr(self.model, "predictor") and self.model.predictor is not None:
            self.model.predictor.trackers = []

    def track_frame(self, frame: np.ndarray) -> List[TrackObservation]:
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False,
        )
        if not results:
            return []
        res = results[0]
        if res.boxes is None or res.keypoints is None or res.boxes.id is None:
            return []

        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        ids = res.boxes.id.int().cpu().numpy()
        kpts_xy = res.keypoints.xy.cpu().numpy()
        kpts_conf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones((len(ids), 17))

        obs: List[TrackObservation] = []
        for i in range(len(ids)):
            kp = np.concatenate([kpts_xy[i], kpts_conf[i][:, None]], axis=-1).astype(np.float32)
            obs.append(
                TrackObservation(
                    track_id=int(ids[i]),
                    bbox=boxes[i].astype(np.float32),
                    keypoints=kp,
                    det_conf=float(confs[i]),
                )
            )
        return obs


def extract_frame_pose_features(
    bbox: np.ndarray,
    keypoints: np.ndarray,
    prev_state: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert one person's (bbox, 17x3 keypoints) into a 71-d camera-invariant feature vector.

    Returns (features_71, state_10) where state_10 stores [l_wrist, r_wrist, l_elbow, r_elbow, torso_center]
    in normalized coordinates for velocity calculation on the next frame.
    """
    x1, y1, x2, y2 = bbox
    bw = max(float(x2 - x1), 1.0)
    bh = max(float(y2 - y1), 1.0)
    bcx, bcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    xy = keypoints[:, :2].astype(np.float32)
    cf = np.clip(keypoints[:, 2].astype(np.float32), 0.0, 1.0)

    # Compute torso anchor & scale (robust fallback to bbox)
    sh_valid = cf[L_SHOULDER] > 0.2 and cf[R_SHOULDER] > 0.2
    hip_valid = cf[L_HIP] > 0.2 and cf[R_HIP] > 0.2
    sh_mid = 0.5 * (xy[L_SHOULDER] + xy[R_SHOULDER]) if sh_valid else np.array([bcx, y1 + 0.25 * bh], dtype=np.float32)
    hip_mid = 0.5 * (xy[L_HIP] + xy[R_HIP]) if hip_valid else np.array([bcx, y1 + 0.60 * bh], dtype=np.float32)
    torso_center = 0.5 * (sh_mid + hip_mid)
    torso_scale = float(np.linalg.norm(sh_mid - hip_mid))
    scale = max(torso_scale, 0.35 * bh, 1.0)

    norm_xy = (xy - torso_center) / scale
    # Zero-out invisible keypoints to avoid wild coordinates
    norm_xy[cf < 0.1] = 0.0
    norm_xy = np.clip(norm_xy, -4.0, 4.0)

    # Semantic shoplifting geometry (wrist proximity to hips/torso/head + posture)
    lw, rw = norm_xy[L_WRIST], norm_xy[R_WRIST]
    lh, rh = norm_xy[L_HIP], norm_xy[R_HIP]
    nose = norm_xy[NOSE]
    geom = np.array(
        [
            np.linalg.norm(lw - lh),
            np.linalg.norm(lw - rh),
            np.linalg.norm(lw),
            np.linalg.norm(lw - nose),
            np.linalg.norm(rw - lh),
            np.linalg.norm(rw - rh),
            np.linalg.norm(rw),
            np.linalg.norm(rw - nose),
            np.clip(bw / bh, 0.1, 3.0),
            float(np.clip((sh_mid[0] - hip_mid[0]) / scale, -2.0, 2.0)),
        ],
        dtype=np.float32,
    )

    # Compact velocity state: normalized wrists, elbows, and image-normalized torso center
    state = np.concatenate(
        [
            lw,
            rw,
            norm_xy[L_ELBOW],
            norm_xy[R_ELBOW],
            np.array([torso_center[0] / scale, torso_center[1] / scale], dtype=np.float32),
        ]
    )
    vel = np.zeros_like(state) if prev_state is None else np.clip(state - prev_state, -3.0, 3.0)

    feat = np.concatenate([norm_xy.reshape(-1), cf, geom, vel]).astype(np.float32)
    return feat, state


def sequence_to_features(bboxes: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
    """Convert a track's (T, 4) bboxes and (T, 17, 3) keypoints into (T, 71) features."""
    feats = np.zeros((len(bboxes), FEATURE_DIM), dtype=np.float32)
    prev_state = None
    for t in range(len(bboxes)):
        feats[t], prev_state = extract_frame_pose_features(bboxes[t], keypoints[t], prev_state)
    return feats
