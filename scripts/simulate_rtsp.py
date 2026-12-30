"""Simulate live multi-camera CCTV feeds running TheftDetectionPipeline concurrently."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATA_DIR, PipelineConfig, RAW_DATA_DIR, RESULTS_DIR  # noqa: E402
from src.pipeline import TheftDetectionPipeline  # noqa: E402


def _run_camera(cam_id: str, source: str, cfg: PipelineConfig, out_dir: Path, max_frames: int) -> dict:
    pipe = TheftDetectionPipeline(cfg)
    summary = pipe.process_source(
        source=source,
        camera_id=cam_id,
        output_dir=out_dir / cam_id,
        save_annotated_video=True,
        max_frames=max_frames,
    )
    return {
        "camera_id": cam_id,
        "source": source,
        "frames": summary.frames_processed,
        "fps": summary.fps,
        "max_score": summary.max_stage1_score,
        "alerts": len(summary.alerts),
        "vlm_calls": summary.vlm_calls,
        "tokens": summary.total_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate live CCTV theft detection across multiple cameras")
    parser.add_argument("--sources", nargs="*", help="Optional RTSP URLs or video paths (defaults to held-out test clips)")
    parser.add_argument("--cams", type=int, default=2, help="Number of concurrent simulated cameras")
    parser.add_argument("--max-frames", type=int, default=150)
    parser.add_argument("--threshold", type=float, default=0.60)
    args = parser.parse_args()

    feeds: List[Tuple[str, str]] = []
    if args.sources:
        for i, src in enumerate(args.sources, start=1):
            feeds.append((f"cam{i}", src))
    else:
        # Pick 1 shoplifting + 1 normal video from test split (or raw dir)
        picks: List[Path] = []
        splits_path = DATA_DIR / "splits.json"
        if splits_path.exists():
            test_items = json.loads(splits_path.read_text(encoding="utf-8"))["test"]
            for target_label in (1, 0):
                cls_name = "shoplifting" if target_label == 1 else "normal"
                for npz_str, y in test_items:
                    if y == target_label:
                        stem = Path(npz_str).stem
                        for ext in (".mp4", ".avi", ".mkv"):
                            cand = RAW_DATA_DIR / cls_name / f"{stem}{ext}"
                            if cand.exists():
                                picks.append(cand)
                                break
                        if len(picks) >= args.cams:
                            break
        if not picks:
            picks = list((RAW_DATA_DIR / "shoplifting").glob("*"))[:1] + list((RAW_DATA_DIR / "normal").glob("*"))[:1]
        for i, p in enumerate(picks[: args.cams], start=1):
            feeds.append((f"cam{i}_{p.parent.name[:4]}", str(p)))

    if not feeds:
        raise RuntimeError("No video/RTSP feeds found to simulate.")

    cfg = PipelineConfig(stage1_threshold=args.threshold, vlm_backend="mock")
    out_dir = RESULTS_DIR / "sim_live"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[sim] Starting {len(feeds)} concurrent CCTV streams...")
    with ThreadPoolExecutor(max_workers=len(feeds)) as pool:
        futs = [pool.submit(_run_camera, cid, src, cfg, out_dir, args.max_frames) for cid, src in feeds]
        results = [f.result() for f in futs]

    print("\n=== LIVE SIMULATION SUMMARY ===")
    for r in results:
        print(
            f"  {r['camera_id']:14s} | frames={r['frames']:3d} | fps={r['fps']:5.1f} | "
            f"max_score={r['max_score']:.3f} | alerts={r['alerts']} | tokens={r['tokens']}"
        )
    (out_dir / "sim_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
