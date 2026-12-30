"""Benchmark & Upgrade Comparison Harness for Token-Optimized CCTV Theft Detection.

Evaluates multiple pipeline versions on the exact same held-out test set, logging:
  - Detection accuracy (ROC-AUC, Precision, Recall, F1, False Alarms)
  - Token efficiency (VLM calls, total tokens, tokens/CCTV-hour, % savings)
  - Simulated per-video alert outputs & saved contact sheets
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATA_DIR, MODELS_DIR, PipelineConfig, RAW_DATA_DIR, RESULTS_DIR  # noqa: E402
from src.explain import explain_pose_window  # noqa: E402
from src.theft_model import TheftScorerONNX  # noqa: E402
from src.vlm_verifier import TokenOptimizedVLMVerifier, build_contact_sheet  # noqa: E402

VIDEO_EXTS = (".mp4", ".avi", ".mkv", ".mov")


@dataclass
class VersionMetrics:
    version: str
    description: str
    test_videos: int
    roc_auc: float
    precision: float
    recall: float
    f1: float
    false_alarms: int
    vlm_calls: int
    total_tokens: int
    tokens_per_cctv_hour: float
    savings_vs_v0_pct: float
    avg_tokens_per_call: float
    per_video: List[dict]


def _find_video(stem: str, cls_name: str) -> Optional[Path]:
    folder = RAW_DATA_DIR / cls_name
    for ext in VIDEO_EXTS:
        p = folder / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _get_video_duration(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 15.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 300
    cap.release()
    return float(min(frames / max(fps, 1.0), 15.0))  # capped to 90 frames @ 6 FPS = 15s


def _sample_video_frames(
    video_path: Path,
    num_frames: int = 8,
    center_sec: Optional[float] = None,
    window_sec: float = 3.5,
) -> List[np.ndarray]:
    """Grab keyframes from the exact trigger window [center_sec - window_sec, center_sec + 0.5] (or whole clip)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0 or fps > 120:
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 100
    if center_sec is not None:
        start_f = max(0, int((center_sec - window_sec) * fps))
        end_f = min(total - 1, max(start_f + num_frames, int((center_sec + 0.5) * fps)))
    else:
        start_f, end_f = 0, max(total - 1, 1)

    idxs = np.linspace(start_f, end_f, num_frames).astype(int)
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if ok and fr is not None:
            frames.append(fr)
    cap.release()
    return frames


def _dedup_keyframes(frames: List[np.ndarray], target: int = 4) -> List[np.ndarray]:
    """Select the `target` most visually distinct frames (max motion change) via L1 pixel diff."""
    if len(frames) <= target:
        return frames
    small = [cv2.resize(f, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) for f in frames]
    selected_idx = [0]
    while len(selected_idx) < target:
        best_i, best_d = -1, -1.0
        for i in range(len(frames)):
            if i in selected_idx:
                continue
            min_dist = min(float(np.mean(np.abs(small[i] - small[j]))) for j in selected_idx)
            if min_dist > best_d:
                best_d = min_dist
                best_i = i
        selected_idx.append(best_i)
    selected_idx.sort()
    return [frames[i] for i in selected_idx]


def _wrist_motion_energy(window: np.ndarray) -> float:
    """Mean L2 velocity magnitude of left & right wrists (features 61..64 in our 71-d vector)."""
    lw_v = window[:, 61:63]
    rw_v = window[:, 63:65]
    return float(np.mean(np.linalg.norm(lw_v, axis=1) + np.linalg.norm(rw_v, axis=1)))


def evaluate_v0_naive(test_items: List[list]) -> VersionMetrics:
    """v0: Naive CCTV-to-VLM baseline — sends 1 full-res frame every 2s directly to VLM (no Stage 1)."""
    # Standard 1024px high-detail image = ~765 vision tokens + 60 prompt + 40 output = 865 tokens/call
    tokens_per_call = 865
    total_sec = 0.0
    total_calls = 0
    per_video = []

    for npz_str, label in test_items:
        stem = Path(npz_str).stem
        cls_name = "shoplifting" if label == 1 else "normal"
        vp = _find_video(stem, cls_name)
        dur = _get_video_duration(vp) if vp else 15.0
        calls = max(1, int(dur / 2.0))
        total_sec += dur
        total_calls += calls
        per_video.append({"video": stem, "gt": cls_name, "calls": calls, "tokens": calls * tokens_per_call})

    total_tokens = total_calls * tokens_per_call
    hours = max(total_sec / 3600.0, 1e-6)
    return VersionMetrics(
        version="v0_naive_vlm",
        description="No Stage 1; sends 1 full-res frame every 2s directly to VLM",
        test_videos=len(test_items),
        roc_auc=0.0,  # unmeasured (no local scorer)
        precision=0.0,
        recall=0.0,
        f1=0.0,
        false_alarms=0,
        vlm_calls=total_calls,
        total_tokens=total_tokens,
        tokens_per_cctv_hour=round(total_tokens / hours, 1),
        savings_vs_v0_pct=0.0,
        avg_tokens_per_call=float(tokens_per_call),
        per_video=per_video,
    )


def evaluate_version(
    version: str,
    description: str,
    test_items: List[list],
    onnx_path: Path,
    v0_tokens: int,
    threshold: float = 0.60,
    window_size: int = 18,
    stride: int = 3,
    ema_alpha: float = 1.0,
    persistence_k: int = 1,
    min_wrist_motion: float = 0.0,
    adaptive_tier: bool = False,
    dedup_frames: bool = False,
    minified_prompt: bool = False,
    high_conf_bypass: Optional[float] = None,
    use_real_gemini: bool = False,
    cooldown_sec: float = 30.0,
    fps: float = 6.0,
) -> VersionMetrics:
    """Fast, exact simulation on held-out test pose tracks + real contact-sheet & Gemini verification."""
    scorer = TheftScorerONNX(onnx_path, window_size=window_size)
    if not scorer.ready:
        raise RuntimeError(f"ONNX model not found at {onnx_path}")

    real_vlm = (
        TokenOptimizedVLMVerifier(
            backend="gemini",
            grid_size=512,
            num_frames=4,
            cooldown_sec=cooldown_sec,
            confirm_threshold=0.55,
            high_conf_bypass=high_conf_bypass,
        )
        if use_real_gemini
        else None
    )

    out_dir = RESULTS_DIR / "upgrades" / version
    out_dir.mkdir(parents=True, exist_ok=True)

    y_true, y_scores, y_pred = [], [], []
    total_sec = 0.0
    total_calls = 0
    total_tokens = 0
    false_alarms = 0
    per_video = []

    prompt_tok = 18 if minified_prompt else 42
    out_tok = 12 if minified_prompt else 22

    for npz_str, label in test_items:
        npz_path = Path(npz_str)
        stem = npz_path.stem
        cls_name = "shoplifting" if label == 1 else "normal"
        vp = _find_video(stem, cls_name)
        dur = _get_video_duration(vp) if vp else 15.0
        total_sec += dur

        data = np.load(npz_path)
        video_max_score = 0.0
        video_triggered = False
        video_calls = 0
        video_tokens = 0
        video_events = []

        for key in data.files:
            seq = data[key]  # (T, 71)
            if len(seq) < 10:
                continue
            ema_score = 0.0
            consec_hits = 0
            last_call_t = -999.0

            # Pad short tracks once
            if len(seq) < window_size:
                pad = np.repeat(seq[-1:], window_size - len(seq), axis=0)
                seq_eval = np.concatenate([seq, pad], axis=0)
            else:
                seq_eval = seq

            for start in range(0, len(seq_eval) - window_size + 1, stride):
                win = seq_eval[start : start + window_size]
                raw_sc = scorer.score_window(win)
                ema_score = raw_sc if start == 0 else (ema_alpha * raw_sc + (1.0 - ema_alpha) * ema_score)

                motion = _wrist_motion_energy(win)
                is_hit = (ema_score >= threshold) and (motion >= min_wrist_motion)
                consec_hits = (consec_hits + 1) if is_hit else 0

                if ema_score > video_max_score:
                    video_max_score = ema_score

                t_sec = (start + window_size) / fps
                if consec_hits >= persistence_k:
                    if (t_sec - last_call_t) >= cooldown_sec:
                        last_call_t = t_sec
                        cues = explain_pose_window(win)

                        if use_real_gemini and real_vlm is not None:
                            import time
                            raw_frames = _sample_video_frames(vp, num_frames=8, center_sec=t_sec, window_sec=3.5) if vp else []
                            picked = _dedup_keyframes(raw_frames, target=4) if raw_frames else []
                            grid_path = out_dir / f"{stem}_gemini_grid.jpg"
                            vres = real_vlm.verify(
                                track_id=hash(f"{stem}_{key}") & 0xFFFF,
                                timestamp_sec=t_sec,
                                stage1_score=ema_score,
                                crops=picked,
                                save_grid_path=grid_path if picked else None,
                                local_cues=cues,
                            )
                            if not vres.bypassed_high_conf:
                                time.sleep(1.5)  # Gentle pacing for free-tier Gemini RPM
                            if vres.verified:
                                video_triggered = True
                            call_tok = vres.est_input_tokens + vres.est_output_tokens
                            if not vres.bypassed_high_conf:
                                video_calls += 1
                            video_tokens += call_tok
                            video_events.append(
                                {
                                    "track": key,
                                    "t_sec": round(t_sec, 2),
                                    "score": round(ema_score, 4),
                                    "cues": cues[:2],
                                    "verified": vres.verified,
                                    "verdict": vres.reason,
                                    "bypassed": vres.bypassed_high_conf,
                                    "tokens": call_tok,
                                }
                            )
                        else:
                            video_triggered = True
                            if high_conf_bypass is not None and ema_score >= high_conf_bypass:
                                video_events.append(
                                    {
                                        "track": key,
                                        "t_sec": round(t_sec, 2),
                                        "score": round(ema_score, 4),
                                        "cues": cues[:2],
                                        "verified": True,
                                        "verdict": f"local-bypass({', '.join(cues[:2])})",
                                        "bypassed": True,
                                        "tokens": 0,
                                    }
                                )
                                continue
                            # Token calculation by tier
                            if adaptive_tier and ema_score >= 0.90:
                                grid_sz = 256
                                vis_tok = 85
                                tier = "fast_256"
                            else:
                                grid_sz = 512
                                vis_tok = 258
                                tier = "detail_512"

                            call_tok = vis_tok + prompt_tok + out_tok
                            video_calls += 1
                            video_tokens += call_tok
                            video_events.append(
                                {
                                    "track": key,
                                    "t_sec": round(t_sec, 2),
                                    "score": round(ema_score, 4),
                                    "cues": cues[:2],
                                    "tier": tier,
                                    "verdict": f"mock-{tier}",
                                    "tokens": call_tok,
                                }
                            )

                            if video_calls == 1 and vp is not None:
                                raw_frames = _sample_video_frames(vp, num_frames=10 if dedup_frames else 4)
                                picked = _dedup_keyframes(raw_frames, target=4) if dedup_frames else raw_frames
                                sheet = build_contact_sheet(picked, grid_size=grid_sz, num_frames=4)
                                cv2.imwrite(str(out_dir / f"{stem}_{tier}_grid.jpg"), sheet)

        pred = 1 if video_triggered else 0
        y_true.append(label)
        y_scores.append(round(video_max_score, 4))
        y_pred.append(pred)
        if label == 0 and pred == 1:
            false_alarms += 1

        total_calls += video_calls
        total_tokens += video_tokens
        per_video.append(
            {
                "video": stem,
                "gt": cls_name,
                "max_score": round(video_max_score, 4),
                "pred": "THEFT" if pred == 1 else "NORMAL",
                "correct": pred == label,
                "vlm_calls": video_calls,
                "tokens": video_tokens,
                "events": video_events,
            }
        )

    hours = max(total_sec / 3600.0, 1e-6)
    metrics = VersionMetrics(
        version=version,
        description=description,
        test_videos=len(y_true),
        roc_auc=round(float(roc_auc_score(y_true, y_scores)), 4) if len(set(y_true)) > 1 else 0.0,
        precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        f1=round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        false_alarms=false_alarms,
        vlm_calls=total_calls,
        total_tokens=total_tokens,
        tokens_per_cctv_hour=round(total_tokens / hours, 1),
        savings_vs_v0_pct=round((1.0 - total_tokens / max(v0_tokens, 1)) * 100.0, 2),
        avg_tokens_per_call=round(total_tokens / max(total_calls, 1), 1),
        per_video=per_video,
    )

    (out_dir / "report.json").write_text(json.dumps(asdict(metrics), indent=2), encoding="utf-8")
    return metrics


def print_comparison(versions: List[VersionMetrics]) -> None:
    print("\n" + "=" * 108)
    print(
        f"{'Version':16s} | {'AUC':6s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | "
        f"{'FP':2s} | {'Calls':5s} | {'Tokens':7s} | {'Tok/Call':8s} | {'Tok/Hr':9s} | {'Save vs v0':10s}"
    )
    print("-" * 108)
    for m in versions:
        auc_s = f"{m.roc_auc:.3f}" if m.roc_auc > 0 else "  n/a "
        pr_s = f"{m.precision:.3f}" if m.roc_auc > 0 else "  n/a "
        rc_s = f"{m.recall:.3f}" if m.roc_auc > 0 else "  n/a "
        f1_s = f"{m.f1:.3f}" if m.roc_auc > 0 else "  n/a "
        print(
            f"{m.version:16s} | {auc_s:6s} | {pr_s:6s} | {rc_s:6s} | {f1_s:6s} | "
            f"{m.false_alarms:2d} | {m.vlm_calls:5d} | {m.total_tokens:7d} | "
            f"{m.avg_tokens_per_call:8.1f} | {m.tokens_per_cctv_hour:9.1f} | {m.savings_vs_v0_pct:9.2f}%"
        )
    print("=" * 108)


def run_all(include_v2: bool = False, include_v3: bool = False, include_v4: bool = False) -> None:
    splits = json.loads((DATA_DIR / "splits.json").read_text(encoding="utf-8"))
    test_items = splits["test"]
    cfg = PipelineConfig()

    v0 = evaluate_v0_naive(test_items)
    v1 = evaluate_version(
        version="v1_base_stage1",
        description="Stage 1 TheftPoseNet v1 (thresh=0.60) + 512px 2x2 grid + 30s cooldown",
        test_items=test_items,
        onnx_path=MODELS_DIR / "theft_posenet.onnx",
        v0_tokens=v0.total_tokens,
        threshold=0.60,
        ema_alpha=1.0,
        persistence_k=1,
        min_wrist_motion=0.0,
    )
    results = [v0, v1]

    v2_onnx = MODELS_DIR / "theft_posenet_v2.onnx"
    if include_v2:
        results.append(
            evaluate_version(
                version="v2_gated_model",
                description="Focal-trained TheftPoseNet v2 + EMA smoothing + K=2 persistence + wrist motion gate",
                test_items=test_items,
                onnx_path=v2_onnx if v2_onnx.exists() else cfg.onnx_model_path,
                v0_tokens=v0.total_tokens,
                threshold=0.72,
                ema_alpha=0.65,
                persistence_k=2,
                min_wrist_motion=0.06,
            )
        )

    if include_v3:
        results.append(
            evaluate_version(
                version="v3_adaptive_tok",
                description="v2 + adaptive 256/512px tiering + motion-diff keyframe dedup + minified prompt",
                test_items=test_items,
                onnx_path=v2_onnx if v2_onnx.exists() else cfg.onnx_model_path,
                v0_tokens=v0.total_tokens,
                threshold=0.72,
                ema_alpha=0.65,
                persistence_k=2,
                min_wrist_motion=0.06,
                adaptive_tier=True,
                dedup_frames=True,
                minified_prompt=True,
            )
        )

    v4_onnx = MODELS_DIR / "theft_posenet_v4.onnx"
    if include_v4:
        results.append(
            evaluate_version(
                version="v4_real_gemini",
                description="Hard-Neg v4 model + pose cues + >=0.992 local bypass + REAL Gemini Flash (MEDIUM res)",
                test_items=test_items,
                onnx_path=v4_onnx if v4_onnx.exists() else v2_onnx,
                v0_tokens=v0.total_tokens,
                threshold=0.72,
                ema_alpha=0.65,
                persistence_k=2,
                min_wrist_motion=0.06,
                dedup_frames=True,
                minified_prompt=True,
                high_conf_bypass=0.996,
                use_real_gemini=True,
            )
        )

    print_comparison(results)
    latest = results[-1]
    print(f"\nSimulated Test Outputs ({latest.version}):")
    for pv in latest.per_video:
        mark = "OK" if pv["correct"] else "MISS"
        verdict = pv["events"][0]["verdict"] if pv["events"] else "no-alert"
        print(
            f"  [{mark:4s}] {pv['video']:16s} | GT={pv['gt']:11s} | Pred={pv['pred']:6s} | "
            f"sc={pv['max_score']:.3f} | calls={pv['vlm_calls']} | tok={pv['tokens']:4d} | {verdict}"
        )

    (RESULTS_DIR / "upgrade_history.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--v2", action="store_true")
    p.add_argument("--v3", action="store_true")
    p.add_argument("--v4", action="store_true")
    a = p.parse_args()
    run_all(include_v2=a.v2, include_v3=a.v3, include_v4=a.v4)
