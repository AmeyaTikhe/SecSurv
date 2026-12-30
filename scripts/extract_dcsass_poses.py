"""Extract YOLO11n-Pose + ByteTrack sequences, suspect bboxes, and timestamps from real-world DCSASS clips."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATA_DIR, PipelineConfig  # noqa: E402
from src.ingest import VideoStreamReader  # noqa: E402
from src.pose_tracker import PoseTracker, sequence_to_features  # noqa: E402

DCSASS_DIR = DATA_DIR / "dcsass"
DCSASS_POSES_DIR = DATA_DIR / "poses_dcsass"
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}


def extract_clip(video_path: Path, tracker: PoseTracker, target_fps: float = 6.0, max_frames: int = 72) -> Dict[str, np.ndarray]:
    tracker.reset()
    reader = VideoStreamReader(str(video_path), target_fps=target_fps)
    t_bboxes: Dict[int, List[np.ndarray]] = {}
    t_kpts: Dict[int, List[np.ndarray]] = {}
    t_ts: Dict[int, List[float]] = {}

    for pkt in reader.frames(max_frames=max_frames):
        for obs in tracker.track_frame(pkt.frame):
            t_bboxes.setdefault(obs.track_id, []).append(obs.bbox)
            t_kpts.setdefault(obs.track_id, []).append(obs.keypoints)
            t_ts.setdefault(obs.track_id, []).append(pkt.timestamp_sec)

    out: Dict[str, np.ndarray] = {}
    for tid, b_list in t_bboxes.items():
        if len(b_list) < 8:
            continue
        b_arr = np.stack(b_list, axis=0).astype(np.float32)
        k_arr = np.stack(t_kpts[tid], axis=0).astype(np.float32)
        ts_arr = np.array(t_ts[tid], dtype=np.float32)
        feats = sequence_to_features(b_arr, k_arr)
        out[f"track_{tid}_feats"] = feats
        out[f"track_{tid}_bboxes"] = b_arr
        out[f"track_{tid}_ts"] = ts_arr
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-per-class", type=int, default=90, help="Max DCSASS clips per class")
    parser.add_argument("--max-frames", type=int, default=72, help="Max frames @ 6 FPS (12s)")
    parser.add_argument("--fps", type=float, default=6.0)
    args = parser.parse_args()

    cfg = PipelineConfig(target_fps=args.fps)
    tracker = PoseTracker(model_name=cfg.pose_model, conf=cfg.det_conf, imgsz=cfg.imgsz)

    t0 = time.perf_counter()
    for cls_name in ("shoplifting", "normal"):
        src_dir = DCSASS_DIR / cls_name
        dst_dir = DCSASS_POSES_DIR / cls_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        all_videos = sorted([p for p in src_dir.glob("*") if p.suffix.lower() in VIDEO_EXTS])
        if len(all_videos) > args.limit_per_class:
            idxs = np.linspace(0, len(all_videos) - 1, args.limit_per_class).astype(int)
            videos = [all_videos[i] for i in idxs]
        else:
            videos = all_videos
        print(f"[dcsass-extract] Class '{cls_name}': {len(videos)} store-diverse clips (out of {len(all_videos)})", flush=True)

        saved = cached = empty = 0
        for idx, vp in enumerate(videos, start=1):
            out_path = dst_dir / f"{vp.stem}.npz"
            if out_path.exists():
                cached += 1
                continue
            tracks = extract_clip(vp, tracker, target_fps=args.fps, max_frames=args.max_frames)
            if not tracks:
                empty += 1
                continue
            np.savez_compressed(out_path, **tracks)
            saved += 1
            if idx % 10 == 0 or idx == len(videos):
                print(
                    f"  [{cls_name}] {idx}/{len(videos)} (saved={saved}, cached={cached}, no_person={empty})",
                    flush=True,
                )

    print(f"[dcsass-extract] Done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
