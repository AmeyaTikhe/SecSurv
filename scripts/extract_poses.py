"""Extract and cache YOLO11n-Pose + ByteTrack sequences (.npz) for fast Stage 1 training."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import POSE_CACHE_DIR, PipelineConfig, RAW_DATA_DIR  # noqa: E402
from src.ingest import VideoStreamReader  # noqa: E402
from src.pose_tracker import PoseTracker, sequence_to_features  # noqa: E402

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}


def extract_video_poses(video_path: Path, tracker: PoseTracker, target_fps: float = 10.0, max_frames: int = 200) -> Dict[str, np.ndarray]:
    tracker.reset()
    reader = VideoStreamReader(str(video_path), target_fps=target_fps)
    track_bboxes: Dict[int, List[np.ndarray]] = {}
    track_kpts: Dict[int, List[np.ndarray]] = {}

    for pkt in reader.frames(max_frames=max_frames):
        obs_list = tracker.track_frame(pkt.frame)
        for obs in obs_list:
            track_bboxes.setdefault(obs.track_id, []).append(obs.bbox)
            track_kpts.setdefault(obs.track_id, []).append(obs.keypoints)

    out: Dict[str, np.ndarray] = {}
    for tid, b_list in track_bboxes.items():
        if len(b_list) < 10:
            continue
        b_arr = np.stack(b_list, axis=0).astype(np.float32)
        k_arr = np.stack(track_kpts[tid], axis=0).astype(np.float32)
        feats = sequence_to_features(b_arr, k_arr)
        out[f"track_{tid}"] = feats
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-per-class", type=int, default=60, help="Max videos per class to process")
    parser.add_argument("--max-frames", type=int, default=180, help="Max subsampled frames per video")
    parser.add_argument("--fps", type=float, default=10.0)
    args = parser.parse_args()

    cfg = PipelineConfig(target_fps=args.fps)
    tracker = PoseTracker(model_name=cfg.pose_model, conf=cfg.det_conf, imgsz=cfg.imgsz)

    t0 = time.perf_counter()
    for cls_name in ("shoplifting", "normal"):
        src_dir = RAW_DATA_DIR / cls_name
        dst_dir = POSE_CACHE_DIR / cls_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        videos = sorted([p for p in src_dir.glob("*") if p.suffix.lower() in VIDEO_EXTS])[: args.limit_per_class]
        print(f"[extract] Class '{cls_name}': {len(videos)} videos", flush=True)

        done = skipped = empty = 0
        for idx, vp in enumerate(videos, start=1):
            out_path = dst_dir / f"{vp.stem}.npz"
            if out_path.exists():
                skipped += 1
                continue
            tracks = extract_video_poses(vp, tracker, target_fps=args.fps, max_frames=args.max_frames)
            if not tracks:
                empty += 1
                continue
            np.savez_compressed(out_path, **tracks)
            done += 1
            if idx % 5 == 0 or idx == len(videos):
                print(f"  [{cls_name}] {idx}/{len(videos)} (saved={done}, cached={skipped}, no_person={empty})", flush=True)

    print(f"[extract] Finished in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
