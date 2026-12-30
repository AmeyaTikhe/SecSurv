"""Evaluate end-to-end TheftDetectionPipeline on held-out test CCTV clips."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATA_DIR, PipelineConfig, RAW_DATA_DIR, RESULTS_DIR  # noqa: E402
from src.pipeline import TheftDetectionPipeline  # noqa: E402

VIDEO_EXTS = (".mp4", ".avi", ".mkv", ".mov")


def _find_video(stem: str, cls_name: str) -> Path | None:
    folder = RAW_DATA_DIR / cls_name
    for ext in VIDEO_EXTS:
        p = folder / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--vlm-backend", type=str, default="mock")
    parser.add_argument("--save-demos", type=int, default=4, help="Save annotated MP4 for first N test videos")
    args = parser.parse_args()

    splits_path = DATA_DIR / "splits.json"
    if not splits_path.exists():
        raise RuntimeError("splits.json not found. Run scripts/train.py first.")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    test_items = splits["test"]

    cfg = PipelineConfig(stage1_threshold=args.threshold, vlm_backend=args.vlm_backend)
    pipe = TheftDetectionPipeline(cfg)

    y_true, y_scores, y_pred = [], [], []
    total_video_sec = 0.0
    total_wall_sec = 0.0
    total_frames = 0
    total_vlm_calls = 0
    total_tokens = 0
    false_alarms = 0

    eval_dir = RESULTS_DIR / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    print(f"[eval] Running end-to-end pipeline on {len(test_items)} held-out test videos...")
    for idx, (npz_str, label) in enumerate(test_items, start=1):
        stem = Path(npz_str).stem
        cls_name = "shoplifting" if label == 1 else "normal"
        vp = _find_video(stem, cls_name)
        if vp is None:
            continue

        save_vid = idx <= args.save_demos
        summary = pipe.process_source(
            source=str(vp),
            camera_id=f"test_{idx:02d}_{cls_name[:4]}_{stem}",
            output_dir=eval_dir / f"{idx:02d}_{stem}",
            save_annotated_video=save_vid,
            max_frames=180,
        )

        pred = 1 if summary.max_stage1_score >= args.threshold else 0
        y_true.append(label)
        y_scores.append(summary.max_stage1_score)
        y_pred.append(pred)
        if label == 0 and pred == 1:
            false_alarms += 1

        total_video_sec += max(summary.duration_video_sec, 1.0)
        total_wall_sec += summary.wall_time_sec
        total_frames += summary.frames_processed
        total_vlm_calls += summary.vlm_calls
        total_tokens += summary.total_tokens

        print(
            f"  [{idx:02d}/{len(test_items)}] {cls_name:11s} | {stem[:22]:22s} | "
            f"score={summary.max_stage1_score:.3f} | pred={pred} | fps={summary.fps:5.1f} | "
            f"vlm_calls={summary.vlm_calls}"
        )

    hours = max(total_video_sec / 3600.0, 1e-6)
    metrics = {
        "test_videos": len(y_true),
        "threshold": args.threshold,
        "roc_auc": round(float(roc_auc_score(y_true, y_scores)), 4) if len(set(y_true)) > 1 else 0.0,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "avg_fps": round(total_frames / max(total_wall_sec, 1e-6), 2),
        "false_alarms_per_hour": round(false_alarms / hours, 2),
        "total_vlm_calls": total_vlm_calls,
        "total_tokens": total_tokens,
        "est_tokens_per_cctv_hour": round(total_tokens / hours, 1),
        "frame_skip_rate_pct": round((1.0 - total_vlm_calls / max(total_frames, 1)) * 100.0, 2),
    }

    (eval_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\n=== BENCHMARK RESULTS ===")
    for k, v in metrics.items():
        print(f"  {k:28s}: {v}")


if __name__ == "__main__":
    main()
