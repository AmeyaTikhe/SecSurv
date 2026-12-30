"""End-to-end real-time CCTV Theft Detection Pipeline."""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional

import cv2
import numpy as np

from config import PipelineConfig, RESULTS_DIR
from .explain import describe_suspect_clothing, explain_pose_window
from .heuristics import ROITheftHeuristics
from .ingest import VideoStreamReader
from .pose_tracker import PoseTracker, TrackObservation, extract_frame_pose_features
from .theft_model import TheftScorerONNX
from .vlm_verifier import TokenOptimizedVLMVerifier, crop_person


@dataclass
class AlertEvent:
    camera_id: str
    track_id: int
    timestamp_sec: float
    stage1_score: float
    heuristic_score: float
    vlm_verified: bool
    vlm_conf: float
    reason: str
    pose_cues: List[str]
    suspect_appearance: str
    bypassed_high_conf: bool
    est_input_tokens: int
    est_output_tokens: int
    grid_path: Optional[str] = None
    clip_path: Optional[str] = None


@dataclass
class RunSummary:
    camera_id: str
    frames_processed: int
    duration_video_sec: float
    wall_time_sec: float
    fps: float
    max_stage1_score: float
    alerts: List[AlertEvent]
    vlm_calls: int
    total_tokens: int


class _TrackBuffer:
    def __init__(self, maxlen: int = 30):
        self.features: Deque[np.ndarray] = deque(maxlen=maxlen)
        self.crops: Deque[np.ndarray] = deque(maxlen=12)
        self.prev_state: Optional[np.ndarray] = None
        self.last_score: float = 0.0
        self.ema_score: float = 0.0
        self.consec_hits: int = 0
        self.frames_seen: int = 0


def _wrist_motion_energy(window: np.ndarray) -> float:
    lw_v = window[:, 61:63]
    rw_v = window[:, 63:65]
    return float(np.mean(np.linalg.norm(lw_v, axis=1) + np.linalg.norm(rw_v, axis=1)))


def draw_annotations(
    frame: np.ndarray,
    observations: List[TrackObservation],
    scores: Dict[int, float],
    threshold: float,
    camera_id: str,
    ts: float,
) -> np.ndarray:
    vis = frame.copy()
    for obs in observations:
        x1, y1, x2, y2 = obs.bbox.astype(int)
        sc = scores.get(obs.track_id, 0.0)
        color = (0, 0, 255) if sc >= threshold else (0, 220, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"ID {obs.track_id} | {sc:.2f}"
        cv2.putText(vis, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        # Draw keypoints (wrists highlighted in yellow)
        for idx, (kx, ky, kc) in enumerate(obs.keypoints):
            if kc > 0.25:
                kcol = (0, 255, 255) if idx in (9, 10) else color
                cv2.circle(vis, (int(kx), int(ky)), 3, kcol, -1)

    header = f"{camera_id} | t={ts:5.1f}s"
    cv2.rectangle(vis, (0, 0), (260, 28), (0, 0, 0), -1)
    cv2.putText(vis, header, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return vis


class TheftDetectionPipeline:
    """Runs Stage 1 (YOLO-Pose + ByteTrack + ONNX TheftPoseNet + Heuristics) + Stage 2 (Token-Optimized VLM)."""

    def __init__(self, cfg: Optional[PipelineConfig] = None):
        self.cfg = cfg or PipelineConfig()
        self.tracker = PoseTracker(
            model_name=self.cfg.pose_model,
            conf=self.cfg.det_conf,
            imgsz=self.cfg.imgsz,
        )
        self.scorer = TheftScorerONNX(self.cfg.onnx_model_path, window_size=self.cfg.window_size)
        self.heuristics = ROITheftHeuristics(self.cfg.roi_polygons)
        self.verifier = TokenOptimizedVLMVerifier(
            backend=self.cfg.vlm_backend,
            model=self.cfg.vlm_model or None,
            endpoint=self.cfg.vlm_endpoint,
            grid_size=self.cfg.vlm_grid_size,
            num_frames=self.cfg.vlm_num_frames,
            cooldown_sec=self.cfg.vlm_cooldown_sec,
            max_output_tokens=self.cfg.vlm_max_output_tokens,
            confirm_threshold=self.cfg.vlm_confirm_threshold,
            high_conf_bypass=self.cfg.vlm_high_conf_bypass,
        )

    def process_source(
        self,
        source: str,
        camera_id: str = "cam1",
        output_dir: Optional[Path] = None,
        save_annotated_video: bool = False,
        max_frames: Optional[int] = None,
    ) -> RunSummary:
        self.tracker.reset()
        self.verifier.reset_cooldowns()
        self.heuristics = ROITheftHeuristics(self.cfg.roi_polygons.get(camera_id, self.cfg.roi_polygons))

        out_dir = output_dir or (RESULTS_DIR / camera_id)
        out_dir.mkdir(parents=True, exist_ok=True)

        reader = VideoStreamReader(source, target_fps=self.cfg.target_fps)
        tracks: Dict[int, _TrackBuffer] = {}
        alerts: List[AlertEvent] = []
        max_stage1 = 0.0
        frames_processed = 0
        last_ts = 0.0

        writer: Optional[cv2.VideoWriter] = None
        annotated_path = out_dir / f"{camera_id}_annotated.mp4"
        t_start = time.perf_counter()

        for pkt in reader.frames(max_frames=max_frames):
            frames_processed += 1
            last_ts = pkt.timestamp_sec
            obs_list = self.tracker.track_frame(pkt.frame)
            frame_scores: Dict[int, float] = {}

            for obs in obs_list:
                buf = tracks.setdefault(obs.track_id, _TrackBuffer(maxlen=self.cfg.window_size))
                feat, buf.prev_state = extract_frame_pose_features(obs.bbox, obs.keypoints, buf.prev_state)
                buf.features.append(feat)
                buf.frames_seen += 1
                if buf.frames_seen % 3 == 1:
                    buf.crops.append(crop_person(pkt.frame, obs.bbox, padding=self.cfg.vlm_crop_padding))

                h_score = self.heuristics.update(obs, pkt.timestamp_sec)
                ml_score = buf.ema_score
                motion_ok = True
                if (
                    self.scorer.ready
                    and len(buf.features) >= self.cfg.min_track_frames
                    and buf.frames_seen % self.cfg.window_stride == 0
                ):
                    win = np.stack(list(buf.features), axis=0)
                    raw_sc = self.scorer.score_window(win)
                    buf.ema_score = raw_sc if buf.ema_score == 0.0 else (0.65 * raw_sc + 0.35 * buf.ema_score)
                    ml_score = buf.ema_score
                    motion_ok = _wrist_motion_energy(win) >= 0.06
                    if ml_score >= self.cfg.stage1_threshold and motion_ok:
                        buf.consec_hits += 1
                    else:
                        buf.consec_hits = 0

                combined = max(ml_score, h_score) if self.heuristics.enabled else ml_score
                buf.last_score = combined
                frame_scores[obs.track_id] = combined
                if combined > max_stage1:
                    max_stage1 = combined

                if combined >= self.cfg.stage1_threshold and (buf.consec_hits >= 2 or h_score >= self.cfg.stage1_threshold):
                    grid_path = out_dir / f"{camera_id}_t{obs.track_id}_{int(pkt.timestamp_sec)}s_grid.jpg"
                    cues = explain_pose_window(np.stack(list(buf.features), axis=0))
                    top_col, bot_col = describe_suspect_clothing(buf.crops[-1] if buf.crops else pkt.frame)
                    appearance = f"{top_col} top, {bot_col} bottoms"
                    res = self.verifier.verify(
                        track_id=obs.track_id,
                        timestamp_sec=pkt.timestamp_sec,
                        stage1_score=combined,
                        crops=list(buf.crops),
                        save_grid_path=grid_path if self.cfg.save_evidence_clips else None,
                        local_cues=cues,
                    )
                    if not res.skipped_cooldown:
                        alerts.append(
                            AlertEvent(
                                camera_id=camera_id,
                                track_id=obs.track_id,
                                timestamp_sec=round(pkt.timestamp_sec, 2),
                                stage1_score=round(combined, 4),
                                heuristic_score=round(h_score, 4),
                                vlm_verified=res.verified,
                                vlm_conf=round(res.confidence, 4),
                                reason=res.reason,
                                pose_cues=cues,
                                suspect_appearance=appearance,
                                bypassed_high_conf=res.bypassed_high_conf,
                                est_input_tokens=res.est_input_tokens,
                                est_output_tokens=res.est_output_tokens,
                                grid_path=str(grid_path) if (self.cfg.save_evidence_clips and not res.bypassed_high_conf) else None,
                                clip_path=str(annotated_path) if save_annotated_video else None,
                            )
                        )

            if save_annotated_video:
                vis = draw_annotations(
                    pkt.frame, obs_list, frame_scores, self.cfg.stage1_threshold, camera_id, pkt.timestamp_sec
                )
                if writer is None:
                    h, w = vis.shape[:2]
                    writer = cv2.VideoWriter(
                        str(annotated_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        self.cfg.target_fps,
                        (w, h),
                    )
                writer.write(vis)

        if writer is not None:
            writer.release()

        wall_time = max(time.perf_counter() - t_start, 1e-6)
        # Save alert log
        if alerts:
            log_path = out_dir / f"{camera_id}_alerts.jsonl"
            with open(log_path, "w", encoding="utf-8") as f:
                for a in alerts:
                    f.write(json.dumps(asdict(a)) + "\n")

        return RunSummary(
            camera_id=camera_id,
            frames_processed=frames_processed,
            duration_video_sec=round(last_ts, 2),
            wall_time_sec=round(wall_time, 2),
            fps=round(frames_processed / wall_time, 2),
            max_stage1_score=round(max_stage1, 4),
            alerts=alerts,
            vlm_calls=self.verifier.total_calls,
            total_tokens=self.verifier.total_input_tokens + self.verifier.total_output_tokens,
        )
