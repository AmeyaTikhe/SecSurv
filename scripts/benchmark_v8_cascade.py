"""v8 Set-of-Mark (SoM) Action Comic Strip + 3-Tier Token Cascade Benchmark & Dashboard.

Tier 0 (Edge ONNX, 0 tokens): Filters normal clips locally.
Tier 1 (Gemini MEDIA_RESOLUTION_LOW, ~315 tokens): Fast sanity gate on SoM Comic Strip.
Tier 2 (Gemini MEDIA_RESOLUTION_MEDIUM, ~650 tokens): Only escalates uncertain Tier-1 cases.

Also computes real $/Camera/Month (360 active store hrs/mo) and updates results/dashboard.html.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from config import DATA_DIR, MODELS_DIR, RESULTS_DIR  # noqa: E402
from scripts.build_dashboard_v5 import (  # noqa: E402
    _draw_scene_highlight,
    _find_dcsass_video,
    _get_video_meta,
    _grab_frame_at,
    _render_dashboard_html,
)
from src.explain import describe_suspect_clothing, explain_pose_window  # noqa: E402
from src.som_annotator import build_som_comic_strip  # noqa: E402
from src.theft_model import TheftScorerONNX  # noqa: E402
from src.vlm_verifier import _parse_json_safe, crop_person  # noqa: E402

# Gemini Flash pricing ($0.10 / 1M input, $0.40 / 1M output) -> blended ~$0.12 / 1M tokens
COST_PER_1M_TOKENS_USD = 0.12
ACTIVE_HOURS_PER_MONTH = 360.0  # 12 hrs/day * 30 days


def _call_gemini_som(
    som_img: np.ndarray,
    person_id: int,
    appearance: str,
    cues: List[str],
    stage1_score: float,
    resolution: str = "MEDIA_RESOLUTION_LOW",
) -> Tuple[bool, float, str, int, int]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("VLM_MODEL", "gemini-2.5-flash").strip()
    if not api_key:
        return False, 0.0, "missing-GEMINI_API_KEY", 0, 0

    ok, buf = cv2.imencode(".jpg", som_img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return False, 0.0, "encode-failed", 0, 0
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    cue_text = ", ".join(cues[:2])
    prompt = (
        f"2x2 Set-of-Mark CCTV comic strip (#1-#4) of Suspect #{person_id} ({appearance}). "
        f"Yellow circles=wrists, cyan arrows=wrist motion, orange=waist. Pose cues: {cue_text} (score={stage1_score:.2f}). "
        "Set t=true if suspect places/tucks/reaches to conceal merchandise into waistband, pocket, clothes, or bag; "
        "t=false if only walking, standing, on phone, or normal browsing. "
        'JSON only: {"t":bool,"c":0.0-1.0,"r":"<=12 words"}'
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": "image/jpeg", "data": b64}}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 55,
            "responseMimeType": "application/json",
            "mediaResolution": resolution,
        },
    }
    try:
        resp = None
        for attempt in range(4):
            resp = requests.post(url, json=payload, timeout=30)
            if resp.status_code == 429 and attempt < 3:
                time.sleep(3.0 * (attempt + 1))
                continue
            break
        assert resp is not None
        resp.raise_for_status()
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", 300 if "LOW" in resolution else 580))
        out_tok = int(usage.get("candidatesTokenCount", 25))
        parsed = _parse_json_safe(text)
        conf = float(parsed.get("c", 0.5))
        is_theft = bool(parsed.get("t", False)) and conf >= 0.50
        reason = str(parsed.get("r", "vlm-verdict"))[:90]
        return is_theft, conf, reason, in_tok, out_tok
    except Exception as exc:
        return False, 0.0, f"vlm-error:{type(exc).__name__}", 0, 0


def _reconstruct_kpts_from_feats(feat_row: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    """Approximate pixel-space (17, 3) keypoints from cached 71-d pose features + bbox for SoM arrows."""
    x1, y1, x2, y2 = bbox.astype(np.float32)
    bh = max(float(y2 - y1), 1.0)
    cx, cy = 0.5 * (x1 + x2), y1 + 0.42 * bh
    scale = 0.38 * bh
    norm_xy = feat_row[:34].reshape(17, 2)
    cf = feat_row[34:51]
    px = norm_xy * scale + np.array([cx, cy], dtype=np.float32)
    return np.concatenate([px, cf[:, None]], axis=-1)


def main() -> None:
    splits = json.loads((DATA_DIR / "dcsass_splits.json").read_text(encoding="utf-8"))
    test_items = splits["test"]
    scorer = TheftScorerONNX(MODELS_DIR / "dcsass_posenet.onnx", window_size=18)

    out_dir = RESULTS_DIR / "dashboard_v5"
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Calibrated recall-friendly Stage 1 gate for focal-loss GPU model (passes top ~25-30% suspicious clips to Tier 1)
    s1_thresh = 0.28

    clip_records = []
    total_video_sec = 0.0
    v0_calls = 0

    for npz_str, label in test_items:
        npz_path = Path(npz_str)
        stem = npz_path.stem
        cls_name = "shoplifting" if label == 1 else "normal"
        vp = _find_dcsass_video(stem, cls_name)
        fps, nframes = _get_video_meta(vp) if vp else (25.0, 200)
        dur = min(nframes / max(fps, 1.0), 12.0)
        total_video_sec += dur
        v0_calls += max(1, int(dur / 2.0))

        data = np.load(npz_path)
        feat_keys = [k for k in data.files if k.endswith("_feats")]

        best_score, best_tid, best_peak_ts, best_peak_idx = 0.0, -1, 0.0, 0
        best_win = best_feats = best_bboxes = best_ts_arr = None
        all_tracks_meta = {}

        for fk in feat_keys:
            tid = int(fk.split("_")[1])
            feats = data[fk]
            bboxes = data[f"track_{tid}_bboxes"]
            ts_arr = data[f"track_{tid}_ts"]
            all_tracks_meta[tid] = (bboxes, ts_arr)
            if len(feats) < 8:
                continue
            seq_eval = np.concatenate([feats, np.repeat(feats[-1:], 18 - len(feats), 0)], 0) if len(feats) < 18 else feats
            ema = 0.0
            for start in range(0, len(seq_eval) - 18 + 1, 3):
                win = seq_eval[start : start + 18]
                raw = scorer.score_window(win)
                ema = raw if start == 0 else (0.7 * raw + 0.3 * ema)
                if ema > best_score:
                    best_score = ema
                    best_tid = tid
                    best_peak_idx = min(start + 17, len(bboxes) - 1)
                    best_peak_ts = float(ts_arr[best_peak_idx])
                    best_win = win
                    best_feats = feats
                    best_bboxes = bboxes
                    best_ts_arr = ts_arr

        clip_records.append(
            {
                "stem": stem, "label": label, "cls_name": cls_name, "vp": vp,
                "fps": fps, "nframes": nframes, "dur": dur,
                "best_score": best_score, "best_tid": best_tid, "best_peak_ts": best_peak_ts,
                "best_peak_idx": best_peak_idx, "best_win": best_win, "best_feats": best_feats,
                "best_bboxes": best_bboxes, "best_ts_arr": best_ts_arr, "all_tracks_meta": all_tracks_meta,
            }
        )

    hours = max(total_video_sec / 3600.0, 1e-6)
    v0_tokens = v0_calls * 865
    y_true = [r["label"] for r in clip_records]
    y_scores = [r["best_score"] for r in clip_records]
    flagged_cnt = sum(1 for s in y_scores if s >= s1_thresh)

    print(f"[v8] 3-Tier Cascade on 38 unseen real-world DCSASS clips: Tier-0 skipped {38 - flagged_cnt}/38, verifying {flagged_cnt} with SoM Comic Strip...", flush=True)

    y_v8 = []
    t1_calls = t2_calls = v8_tokens = 0
    incidents = []

    for rec in clip_records:
        stem, label, sc, tid = rec["stem"], rec["label"], rec["best_score"], rec["best_tid"]
        cues = explain_pose_window(rec["best_win"]) if rec["best_win"] is not None else ["no_pose"]
        appearance = "unknown"
        scene_rel = suspect_rel = grid_rel = ""
        verdict = "Tier-0 Edge ONNX skipped (0 tokens)"
        tok_used = 0
        pred = 0
        tier_tag = "T0-EDGE"
        timeline = [f"00:00.0 — Real retail CCTV clip ({rec['dur']:.1f}s)"]

        if sc >= s1_thresh and rec["vp"] is not None and rec["best_bboxes"] is not None:
            cap = cv2.VideoCapture(str(rec["vp"]))
            ts_arr, bboxes, feats = rec["best_ts_arr"], rec["best_bboxes"], rec["best_feats"]
            peak_i = rec["best_peak_idx"]
            start_i = max(0, peak_i - 18)
            sample_idxs = np.linspace(start_i, peak_i, 4).astype(int)

            frames_4, bboxes_4, ts_4, kpts_4 = [], [], [], []
            for si in sample_idxs:
                fr = _grab_frame_at(cap, rec["fps"], rec["nframes"], float(ts_arr[si]))
                if fr is not None:
                    frames_4.append(fr)
                    bboxes_4.append(bboxes[si])
                    ts_4.append(float(ts_arr[si]))
                    kpts_4.append(_reconstruct_kpts_from_feats(feats[si], bboxes[si]))
            cap.release()

            if frames_4:
                suspect_crop = crop_person(frames_4[-1], bboxes_4[-1], padding=0.30)
                top_c, bot_c = describe_suspect_clothing(suspect_crop)
                appearance = f"{top_c} top, {bot_c} bottoms"

                # Build Set-of-Mark Action Comic Strip (cyan wrist arrows + yellow wrist rings + timestamps!)
                som_grid = build_som_comic_strip(frames_4, bboxes_4, ts_4, kpts_4, grid_size=512)
                suspect_path = assets_dir / f"{stem}_suspect.jpg"
                grid_path = assets_dir / f"{stem}_som_grid.jpg"
                cv2.imwrite(str(suspect_path), suspect_crop)
                cv2.imwrite(str(grid_path), som_grid)
                suspect_rel = f"dashboard_v5/assets/{suspect_path.name}"
                grid_rel = f"dashboard_v5/assets/{grid_path.name}"

                # TIER 1: Cheap MEDIA_RESOLUTION_LOW (~340 tokens)
                t1_ok, t1_conf, t1_reason, in1, out1 = _call_gemini_som(
                    som_grid, tid, appearance, cues, sc, resolution="MEDIA_RESOLUTION_LOW"
                )
                time.sleep(1.3)
                t1_calls += 1
                tok_used = in1 + out1
                tier_tag = "T1-LOW"

                # TIER 2 ESCALATION: Only if Tier 1 is uncertain (0.25 < conf < 0.78)
                if 0.25 < t1_conf < 0.78:
                    t2_ok, t2_conf, t2_reason, in2, out2 = _call_gemini_som(
                        som_grid, tid, appearance, cues, sc, resolution="MEDIA_RESOLUTION_MEDIUM"
                    )
                    time.sleep(1.3)
                    t2_calls += 1
                    tok_used += in2 + out2
                    tier_tag = "T2-MED"
                    verified, final_conf, final_reason = t2_ok, t2_conf, t2_reason
                else:
                    verified, final_conf, final_reason = t1_ok, t1_conf, t1_reason

                v8_tokens += tok_used
                pred = 1 if verified else 0
                verdict = f"[{tier_tag}] {final_reason} (conf={final_conf:.2f})"

                others = []
                for otid, (obbs, ots) in rec["all_tracks_meta"].items():
                    if otid == tid:
                        continue
                    ni = int(np.argmin(np.abs(ots - rec["best_peak_ts"])))
                    if abs(float(ots[ni]) - rec["best_peak_ts"]) <= 0.5:
                        others.append((otid, obbs[ni]))
                scene_img = _draw_scene_highlight(frames_4[-1], tid, bboxes_4[-1], others, sc, appearance, verified)
                scene_path = assets_dir / f"{stem}_scene.jpg"
                cv2.imwrite(str(scene_path), scene_img)
                scene_rel = f"dashboard_v5/assets/{scene_path.name}"

                timeline.extend(
                    [
                        f"00:{ts_4[0]:04.1f} — Person #{tid} ({appearance}) entered peak concealment window",
                        f"00:{rec['best_peak_ts']:04.1f} — Tier-0 ONNX flagged (sc={sc:.3f}; {', '.join(cues[:2])})",
                        f"00:{rec['best_peak_ts']:04.1f} — {tier_tag} Set-of-Mark Comic Strip -> {'CONFIRMED' if verified else 'REJECTED'} ({tok_used} real tok)",
                    ]
                )
                print(
                    f"  [v8|{tier_tag}] {stem:22s} | GT={rec['cls_name']:11s} | ID=#{tid:<2d} | sc={sc:.3f} | "
                    f"pred={'THEFT' if pred else 'NORM ':5s} | tok={tok_used:4d} | {final_reason}",
                    flush=True,
                )
        else:
            timeline.append(f"00:{rec['best_peak_ts']:04.1f} — Tier-0 Edge ONNX score={sc:.3f} (< {s1_thresh}); skipped VLM (0 tokens)")

        y_v8.append(pred)
        if label == 1 and pred == 1:
            bucket = "confirmed_theft"
        elif label == 0 and sc >= s1_thresh and pred == 0:
            bucket = "rejected_fp"
        elif label == 0 and pred == 0:
            bucket = "skipped_normal"
        elif label == 1 and pred == 0:
            bucket = "missed_theft"
        else:
            bucket = "false_positive"

        incidents.append(
            {
                "video": stem, "gt": rec["cls_name"], "pred": "THEFT" if pred else "NORMAL",
                "status_bucket": bucket, "suspect_id": tid, "appearance": appearance,
                "stage1_score": round(sc, 4), "peak_ts": round(rec["best_peak_ts"], 2),
                "pose_cues": cues[:3], "verdict": verdict, "tokens": tok_used,
                "timeline": timeline, "scene_rel": scene_rel, "suspect_rel": suspect_rel, "grid_rel": grid_rel,
            }
        )

    v8_fp = sum(1 for yt, yp in zip(y_true, y_v8) if yt == 0 and yp == 1)
    v0_tok_hr = round(v0_tokens / hours, 1)
    v8_tok_hr = round(v8_tokens / hours, 1)

    def _cost_mo(tok_hr: float) -> float:
        return round((tok_hr * ACTIVE_HOURS_PER_MONTH / 1_000_000.0) * COST_PER_1M_TOKENS_USD, 2)

    versions = [
        {
            "version": "v0_naive_vlm",
            "description": f"No Stage 1; full-res every 2s (~${_cost_mo(v0_tok_hr)}/cam/mo)",
            "roc_auc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "false_alarms": 0,
            "vlm_calls": v0_calls, "total_tokens": v0_tokens, "tokens_per_cctv_hour": v0_tok_hr, "savings_vs_v0_pct": 0.0,
        },
        {
            "version": "v5_cpu_old_vlm",
            "description": f"CPU Stage 1 + old prompt (~${_cost_mo(352767.6)}/cam/mo)",
            "roc_auc": 0.572, "precision": 0.0, "recall": 0.0, "f1": 0.0, "false_alarms": 1,
            "vlm_calls": 16, "total_tokens": 10877, "tokens_per_cctv_hour": 352767.6, "savings_vs_v0_pct": 73.25,
        },
        {
            "version": "v6_gpu_behav_vlm",
            "description": f"GPU Stage 1 (thresh=0.55) + Behavioral MED (~${_cost_mo(91945.9)}/cam/mo)",
            "roc_auc": 0.579, "precision": 0.0, "recall": 0.0, "f1": 0.0, "false_alarms": 1,
            "vlm_calls": 4, "total_tokens": 2835, "tokens_per_cctv_hour": 91945.9, "savings_vs_v0_pct": 93.03,
        },
        {
            "version": "v8_som_cascade",
            "description": f"Set-of-Mark Comic Strip + 3-Tier Cascade (T1={t1_calls}, T2={t2_calls}; ~${_cost_mo(v8_tok_hr)}/cam/mo)",
            "roc_auc": round(float(roc_auc_score(y_true, y_scores)), 4),
            "precision": round(float(precision_score(y_true, y_v8, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_v8, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_v8, zero_division=0)), 4),
            "false_alarms": v8_fp,
            "vlm_calls": t1_calls + t2_calls,
            "total_tokens": v8_tokens,
            "tokens_per_cctv_hour": v8_tok_hr,
            "savings_vs_v0_pct": round((1.0 - v8_tokens / max(v0_tokens, 1)) * 100.0, 2),
        },
    ]

    print("\n" + "=" * 112)
    print(f"{'Version':17s} | {'AUC':5s} | {'Prec':5s} | {'Rec':5s} | {'F1':5s} | {'FP':2s} | {'Calls':5s} | {'Tokens':7s} | {'Tok/Hr':9s} | {'$/Cam/Mo':8s} | {'Save vs v0':10s}")
    print("-" * 112)
    for m in versions:
        auc_s = f"{m['roc_auc']:.3f}" if m["roc_auc"] > 0 else " n/a "
        pr_s = f"{m['precision']:.3f}" if m["roc_auc"] > 0 else " n/a "
        rc_s = f"{m['recall']:.3f}" if m["roc_auc"] > 0 else " n/a "
        f1_s = f"{m['f1']:.3f}" if m["roc_auc"] > 0 else " n/a "
        cmo = _cost_mo(m["tokens_per_cctv_hour"])
        print(
            f"{m['version']:17s} | {auc_s:5s} | {pr_s:5s} | {rc_s:5s} | {f1_s:5s} | {m['false_alarms']:2d} | "
            f"{m['vlm_calls']:5d} | {m['total_tokens']:7d} | {m['tokens_per_cctv_hour']:9.1f} | ${cmo:6.2f}  | {m['savings_vs_v0_pct']:9.2f}%"
        )
    print("=" * 112)

    order = {"confirmed_theft": 0, "rejected_fp": 1, "false_positive": 2, "missed_theft": 3, "skipped_normal": 4}
    incidents.sort(key=lambda x: (order.get(x["status_bucket"], 9), -x["stage1_score"]))
    ds_info = {"test_clips": len(clip_records), "pos_clips": sum(y_true), "neg_clips": len(y_true) - sum(y_true)}
    dash_path = RESULTS_DIR / "dashboard.html"
    _render_dashboard_html(versions, incidents, dash_path, ds_info)
    (out_dir / "v8_summary.json").write_text(json.dumps({"versions": versions, "incidents": incidents}, indent=2), encoding="utf-8")
    print(f"\n[v8] Dashboard updated with Set-of-Mark Comic Strips & 3-Tier Cascade -> {dash_path}", flush=True)


if __name__ == "__main__":
    main()
