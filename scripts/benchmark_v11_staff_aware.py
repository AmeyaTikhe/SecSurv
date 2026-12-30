"""v11 Staff-Aware Generalized Benchmark on ALL 38 Unseen Real-World DCSASS Clips.

Combines:
  - Stage 1: VadCLIP (OpenCLIP ViT-B-32 + 250 KB ONNX Head, 0.797 unseen-store ROC-AUC, 0 tokens)
  - Stage 2: Full-Scene Tile #1 + Focused Action Tiles #2-#4 + Auto-CLAHE + Staff-Aware 4-Pattern Prompt
             (clothes concealment, bag stuffing, counter theft, grab-and-run; explicitly clears staff!)
  - Evaluates EVERY flagged person track (not just 1!) and updates results/dashboard.html.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATA_DIR, MODELS_DIR, PipelineConfig, RESULTS_DIR  # noqa: E402
from scripts.benchmark_v8_5_research import _cost_mo, _select_arc_keyframes  # noqa: E402
from scripts.build_dashboard_v5 import (  # noqa: E402
    _draw_scene_highlight,
    _find_dcsass_video,
    _get_video_meta,
    _grab_frame_at,
    _render_dashboard_html,
)
from scripts.test_vadclip_ab import extract_clip_12  # noqa: E402
from src.explain import describe_suspect_clothing, explain_pose_window  # noqa: E402
from src.som_annotator import build_hybrid_som_grid  # noqa: E402
from src.vadclip_scorer import VadCLIPScorer  # noqa: E402
from src.vlm_verifier import TokenOptimizedVLMVerifier, crop_person  # noqa: E402


def main() -> None:
    cfg = PipelineConfig()
    splits = json.loads((DATA_DIR / "dcsass_splits.json").read_text(encoding="utf-8"))
    test_items = splits["test"]

    vadclip = VadCLIPScorer(cfg.vadclip_onnx_path)
    verifier = TokenOptimizedVLMVerifier(backend="gemini", max_output_tokens=105)

    out_dir = RESULTS_DIR / "dashboard_v5"
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    thresh = cfg.vadclip_threshold  # 0.460 — eliminates low-score normal noise while keeping high recall!
    print(f"[v11] Running Staff-Aware VadCLIP + 4-Pattern Gemini Benchmark on {len(test_items)} unseen DCSASS clips (thresh={thresh})...", flush=True)

    y_true, y_sc, y_pred = [], [], []
    total_sec = 0.0
    v0_calls = 0
    total_tok = 0
    total_calls = 0
    incidents = []

    for idx, (npz_str, label) in enumerate(test_items, 1):
        npz_path = Path(npz_str)
        stem = npz_path.stem
        cls_name = "shoplifting" if label == 1 else "normal"
        vp = _find_dcsass_video(stem, cls_name)
        fps, nframes = _get_video_meta(vp) if vp else (25.0, 200)
        dur = min(nframes / max(fps, 1.0), 12.0)
        total_sec += dur
        v0_calls += max(1, int(dur / 2.0))

        emb12 = extract_clip_12(vp, vadclip.clip_model, vadclip.preprocess) if vp else None
        if emb12 is not None:
            logit = float(vadclip.session.run(["logit"], {"clip_seq": emb12[None, :, :].astype(np.float32)})[0][0])
            sc = float(1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0))))
        else:
            sc = 0.0

        data = np.load(npz_path)
        feat_keys = [k for k in data.files if k.endswith("_feats")]
        # Sort tracks by length descending; check up to top 2 active people in multi-person clips!
        track_list = []
        for fk in feat_keys:
            tid = int(fk.split("_")[1])
            feats, bbs, ts_a = data[fk], data[f"track_{tid}_bboxes"], data[f"track_{tid}_ts"]
            if len(feats) >= 6:
                track_list.append((len(feats), tid, feats, bbs, ts_a))
        track_list.sort(key=lambda x: -x[0])

        y_true.append(label)
        y_sc.append(sc)
        pred = 0
        clip_tok = 0
        clip_verdict = "Tier-0 VadCLIP skipped (0 tokens)"
        clip_tid = track_list[0][1] if track_list else -1
        clip_app = "unknown"
        clip_cues = ["vadclip_normal"]
        scene_rel = suspect_rel = grid_rel = ""
        peak_ts = 0.0
        timeline = [f"00:00.0 — Real retail CCTV clip ({dur:.1f}s)"]

        if sc >= thresh and vp is not None and track_list:
            # Check up to 2 primary tracks if the 1st person is cleared as STAFF (e.g., Shoplifting021 shopkeeper vs customer!)
            for rank, (_, tid, feats, bbs, ts_a) in enumerate(track_list[:2]):
                peak_i = len(bbs) // 2
                peak_ts = float(ts_a[peak_i])
                s_idxs = _select_arc_keyframes(feats, peak_i)
                cap = cv2.VideoCapture(str(vp))
                f4, b4, t4 = [], [], []
                for si in s_idxs:
                    fr = _grab_frame_at(cap, fps, nframes, float(ts_a[si]))
                    if fr is not None:
                        f4.append(fr); b4.append(bbs[si]); t4.append(float(ts_a[si]))
                cap.release()
                if not f4:
                    continue

                p_slot = min(2, len(f4) - 1)
                mug = crop_person(f4[p_slot], b4[p_slot], padding=0.30)
                top_c, bot_c = describe_suspect_clothing(mug)
                appearance = f"{top_c} top, {bot_c} bottoms"
                grid = build_hybrid_som_grid(f4, b4, t4, grid_size=512)
                cues = explain_pose_window(feats[-18:])

                verifier.reset_cooldowns()
                res = verifier.verify(
                    tid, peak_ts, sc, [mug],
                    local_cues=cues, grid_override=grid, force_recheck=True,
                )
                time.sleep(1.5)
                tok = res.est_input_tokens + res.est_output_tokens
                clip_tok += tok
                total_tok += tok
                total_calls += 1

                clip_tid, clip_app, clip_cues, clip_verdict = tid, appearance, cues, res.reason
                suspect_p = assets_dir / f"{stem}_suspect.jpg"
                grid_p = assets_dir / f"{stem}_v11_grid.jpg"
                scene_p = assets_dir / f"{stem}_scene.jpg"
                cv2.imwrite(str(suspect_p), mug)
                cv2.imwrite(str(grid_p), grid)
                scene_img = _draw_scene_highlight(f4[p_slot], tid, b4[p_slot], [], sc, appearance, res.verified)
                cv2.imwrite(str(scene_p), scene_img)
                suspect_rel = f"dashboard_v5/assets/{suspect_p.name}"
                grid_rel = f"dashboard_v5/assets/{grid_p.name}"
                scene_rel = f"dashboard_v5/assets/{scene_p.name}"

                timeline.append(f"00:{peak_ts:04.1f} — Person #{tid} ({appearance}) -> {res.reason} ({tok} tok)")
                if res.verified:
                    pred = 1
                    break
                # Only check 2nd person if 1st person was flagged as STAFF (avoids wasting tokens on normal clips!)
                if "|STAFF]" not in res.reason:
                    break

            print(
                f"  [v11] {stem:22s} | GT={cls_name:11s} | sc={sc:.3f} | ID=#{clip_tid:<2d} | "
                f"pred={'THEFT' if pred else 'NORM ':5s} | tok={clip_tok:4d} | {clip_verdict}",
                flush=True,
            )

        y_pred.append(pred)
        bucket = (
            "confirmed_theft" if (label == 1 and pred == 1)
            else "rejected_fp" if (label == 0 and sc >= thresh and pred == 0)
            else "skipped_normal" if (label == 0 and pred == 0)
            else "missed_theft" if (label == 1 and pred == 0)
            else "false_positive"
        )
        incidents.append(
            {
                "video": stem, "gt": cls_name, "pred": "THEFT" if pred else "NORMAL",
                "status_bucket": bucket, "suspect_id": clip_tid, "appearance": clip_app,
                "stage1_score": round(sc, 4), "peak_ts": round(peak_ts, 2),
                "pose_cues": clip_cues[:3], "verdict": clip_verdict, "tokens": clip_tok,
                "timeline": timeline, "scene_rel": scene_rel, "suspect_rel": suspect_rel, "grid_rel": grid_rel,
            }
        )

    hours = max(total_sec / 3600.0, 1e-6)
    v0_tok = v0_calls * 865
    v0_tok_hr = round(v0_tok / hours, 1)
    vc_auc = round(float(roc_auc_score(y_true, y_sc)), 4)
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec_m = recall_score(y_true, y_pred, zero_division=0)
    f1_m = f1_score(y_true, y_pred, zero_division=0)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    save_pct = (1.0 - total_tok / max(v0_tok, 1)) * 100.0
    tok_hr = round(total_tok / hours, 1)

    print("\n=== FULL COMPARISON: v0 -> v8.5 -> v10 -> v11 (Staff-Aware 4-Pattern) ===")
    print(f"  v8.5_research_som : AUC=0.579 | Acc=76.3% | Prec=0.833 | Rec=0.385 | F1=0.526 | FP=1 | Tokens=5391  | Save=86.74% | $7.55/mo")
    print(f"  v10_vadclip_old   : AUC=0.797 | Acc=78.9% | Prec=1.000 | Rec=0.385 | F1=0.556 | FP=0 | Tokens=10501 | Save=74.17% | $14.71/mo")
    print(f"  v11_staff_aware   : AUC={vc_auc:.3f} | Acc={acc*100:4.1f}% | Prec={prec:.3f} | Rec={rec_m:.3f} | F1={f1_m:.3f} | FP={fp} | Tokens={total_tok:5d} | Save={save_pct:.2f}% | ${_cost_mo(tok_hr):.2f}/mo")

    versions = [
        {"version": "v0_naive_vlm", "description": f"Full-res every 2s (~${_cost_mo(v0_tok_hr)}/cam/mo)", "roc_auc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "false_alarms": 0, "vlm_calls": v0_calls, "total_tokens": v0_tok, "tokens_per_cctv_hour": v0_tok_hr, "savings_vs_v0_pct": 0.0},
        {"version": "v8.5_pose_som", "description": "Pose Stage 1 + Hybrid 2-Factor (~$7.55/cam/mo)", "roc_auc": 0.579, "precision": 0.833, "recall": 0.385, "f1": 0.526, "false_alarms": 1, "vlm_calls": 11, "total_tokens": 5391, "tokens_per_cctv_hour": 174843.2, "savings_vs_v0_pct": 86.74},
        {"version": "v10_vadclip_old", "description": "VadCLIP Stage 1 + narrow shelf-only prompt (~$14.71/cam/mo)", "roc_auc": 0.797, "precision": 1.000, "recall": 0.385, "f1": 0.556, "false_alarms": 0, "vlm_calls": 21, "total_tokens": 10501, "tokens_per_cctv_hour": 340573.0, "savings_vs_v0_pct": 74.17},
        {"version": "v11_staff_aware", "description": f"VadCLIP (0.46) + Full-Scene Staff Exclusion + 4-Pattern Theft (~${_cost_mo(tok_hr)}/cam/mo)", "roc_auc": vc_auc, "precision": round(float(prec), 4), "recall": round(float(rec_m), 4), "f1": round(float(f1_m), 4), "false_alarms": fp, "vlm_calls": total_calls, "total_tokens": total_tok, "tokens_per_cctv_hour": tok_hr, "savings_vs_v0_pct": round(save_pct, 2)},
    ]
    order = {"confirmed_theft": 0, "rejected_fp": 1, "false_positive": 2, "missed_theft": 3, "skipped_normal": 4}
    incidents.sort(key=lambda x: (order.get(x["status_bucket"], 9), -x["stage1_score"]))
    _render_dashboard_html(versions, incidents, RESULTS_DIR / "dashboard.html", {"test_clips": len(test_items), "pos_clips": sum(y_true), "neg_clips": len(y_true) - sum(y_true)})
    (out_dir / "v11_summary.json").write_text(json.dumps({"versions": versions, "incidents": incidents}, indent=2), encoding="utf-8")
    print("[v11] Dashboard updated -> d:/SecSurv/results/dashboard.html", flush=True)


if __name__ == "__main__":
    main()
