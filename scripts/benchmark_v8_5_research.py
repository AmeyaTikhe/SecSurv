"""v8.5 Research-Upgraded Stage 2 Benchmark (Zero-Token Improvements on top of v8_pose_som):
  1. ASK-Hint (Oct 2025): Neutral counterfactual 2-factor prompt (item_held AND concealed) — kills confirmation bias.
  2. Less is More / KTV (2025): Non-redundant Before -> Grab -> Peak -> After keyframe selection (no visual echoes).
  3. VA-GPT (Aug 2025): Hybrid 2x2 grid (Tile #1 wide shelf context, Tiles #2-#4 zoomed suspect + wrist arrows).
  4. KVTP (Mar 2025): Tier-1 early-exit whenever item_held=false -> slashes wasted Tier-2 escalations.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from config import DATA_DIR, MODELS_DIR, RESULTS_DIR  # noqa: E402
from scripts.benchmark_v8_cascade import (  # noqa: E402
    ACTIVE_HOURS_PER_MONTH,
    COST_PER_1M_TOKENS_USD,
    _reconstruct_kpts_from_feats,
)
from scripts.build_dashboard_v5 import (  # noqa: E402
    _draw_scene_highlight,
    _find_dcsass_video,
    _get_video_meta,
    _grab_frame_at,
    _render_dashboard_html,
)
from src.explain import describe_suspect_clothing, explain_pose_window  # noqa: E402
from src.som_annotator import build_hybrid_som_grid  # noqa: E402
from src.theft_model import TheftScorerONNX  # noqa: E402
from src.vlm_verifier import _parse_json_safe, crop_person  # noqa: E402


def _cost_mo(tok_hr: float) -> float:
    return round((tok_hr * ACTIVE_HOURS_PER_MONTH / 1_000_000.0) * COST_PER_1M_TOKENS_USD, 2)


def _select_arc_keyframes(feats: np.ndarray, peak_i: int) -> List[int]:
    """Select 4 non-redundant keyframes: [BEFORE, MAX-MOTION GRAB, PEAK, AFTER] (eliminates visual echoes)."""
    n = len(feats)
    if n <= 4:
        return np.linspace(0, max(n - 1, 0), 4).astype(int).tolist()

    before_i = max(0, peak_i - 26)
    after_i = min(n - 1, peak_i + 12)
    if after_i == peak_i and peak_i > before_i + 2:
        # If peak is at the end of clip, shift peak slightly left so AFTER is distinct
        after_i = peak_i
        peak_i = max(before_i + 2, peak_i - 4)

    # Pick GRAB frame between before_i and peak_i with highest wrist velocity (features 61..65)
    if peak_i > before_i + 1:
        seg = feats[before_i + 1 : peak_i]
        wrist_v = np.linalg.norm(seg[:, 61:63], axis=1) + np.linalg.norm(seg[:, 63:65], axis=1)
        grab_i = before_i + 1 + int(np.argmax(wrist_v))
    else:
        grab_i = min(before_i + 1, peak_i)

    return [before_i, grab_i, peak_i, after_i]


def _call_gemini_neutral_2factor(
    hybrid_img: np.ndarray,
    person_id: int,
    appearance: str,
    resolution: str = "MEDIA_RESOLUTION_LOW",
) -> Tuple[bool, bool, float, str, int, int]:
    """ASK-Hint neutral 2-factor prompt: checks (item_held, concealed) WITHOUT biasing Gemini toward theft."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("VLM_MODEL", "gemini-2.5-flash").strip()
    if not api_key:
        return False, False, 0.0, "missing-GEMINI_API_KEY", 0, 0

    ok, buf = cv2.imencode(".jpg", hybrid_img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return False, False, 0.0, "encode-failed", 0, 0
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    prompt = (
        f"Low-res retail CCTV 2x2 sequence (1:BEFORE wide shelf view, 2:GRAB, 3:PEAK, 4:AFTER) of Shopper #{person_id} ({appearance}). "
        "Note: small items are often too blurry to see in 240p CCTV, so judge by body sequence only. "
        "Answer two observable macro-actions: "
        "(1) shelf_reach: Did the shopper reach toward or touch a store shelf/display/counter in frames 1-2? (false if just walking past) "
        "(2) body_conceal: After reaching, did their hand move into their waistband, pocket, jacket, or personal bag in frames 2-4? "
        'Reply JSON only: {"shelf_reach":bool,"body_conceal":bool,"c":0.0-1.0,"r":"<=12 words objective observation"}'
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": "image/jpeg", "data": b64}}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 65,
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
        in_tok = int(usage.get("promptTokenCount", 320 if "LOW" in resolution else 600))
        out_tok = int(usage.get("candidatesTokenCount", 30))
        parsed = _parse_json_safe(text)
        shelf_reach = bool(parsed.get("shelf_reach", False))
        body_conceal = bool(parsed.get("body_conceal", False))
        conf = float(parsed.get("c", 0.5))
        reason = str(parsed.get("r", "vlm-verdict"))[:95]
        return shelf_reach, body_conceal, conf, reason, in_tok, out_tok
    except Exception as exc:
        return False, False, 0.0, f"vlm-error:{type(exc).__name__}", 0, 0


def main() -> None:
    splits = json.loads((DATA_DIR / "dcsass_splits.json").read_text(encoding="utf-8"))
    test_items = splits["test"]
    scorer = TheftScorerONNX(MODELS_DIR / "dcsass_posenet.onnx", window_size=18)

    out_dir = RESULTS_DIR / "dashboard_v5"
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    s1_thresh = 0.28  # Identical Stage 1 gate to v8_pose_som for exact apples-to-apples Stage 2 comparison!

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
    v0_tok_hr = round(v0_tokens / hours, 1)
    y_true = [r["label"] for r in clip_records]
    y_scores = [r["best_score"] for r in clip_records]
    flagged_cnt = sum(1 for s in y_scores if s >= s1_thresh)

    print(f"[v8.5] Running Research-Upgraded Stage 2 (Hybrid Wide+Zoom + Before/Grab/Peak/After + Neutral 2-Factor) on {flagged_cnt}/38 clips...", flush=True)

    y_pred = []
    t1_calls = t2_calls = total_tok = 0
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
            sample_idxs = _select_arc_keyframes(feats, rec["best_peak_idx"])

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
                peak_slot = min(2, len(frames_4) - 1)
                suspect_crop = crop_person(frames_4[peak_slot], bboxes_4[peak_slot], padding=0.30)
                top_c, bot_c = describe_suspect_clothing(suspect_crop)
                appearance = f"{top_c} top, {bot_c} bottoms"

                hybrid_grid = build_hybrid_som_grid(frames_4, bboxes_4, ts_4, kpts_4, grid_size=512)
                suspect_path = assets_dir / f"{stem}_suspect.jpg"
                grid_path = assets_dir / f"{stem}_hybrid_grid.jpg"
                cv2.imwrite(str(suspect_path), suspect_crop)
                cv2.imwrite(str(grid_path), hybrid_grid)
                suspect_rel = f"dashboard_v5/assets/{suspect_path.name}"
                grid_rel = f"dashboard_v5/assets/{grid_path.name}"

                # TIER 1 (LOW): Neutral 2-factor check — instant exit if item_held=False!
                held1, conc1, conf1, r1, in1, out1 = _call_gemini_neutral_2factor(
                    hybrid_grid, tid, appearance, resolution="MEDIA_RESOLUTION_LOW"
                )
                time.sleep(1.5)
                t1_calls += 1
                tok_used = in1 + out1
                tier_tag = "T1-LOW"

                # KVTP early-exit: only escalate to Tier 2 if shelf_reach=True and concealment is uncertain
                if not held1:
                    verified, final_conf, final_reason = False, conf1, f"no-shelf-reach: {r1}"
                elif held1 and conc1 and conf1 >= 0.72:
                    verified, final_conf, final_reason = True, conf1, r1
                else:
                    held2, conc2, conf2, r2, in2, out2 = _call_gemini_neutral_2factor(
                        hybrid_grid, tid, appearance, resolution="MEDIA_RESOLUTION_MEDIUM"
                    )
                    time.sleep(1.5)
                    t2_calls += 1
                    tok_used += in2 + out2
                    tier_tag = "T2-MED"
                    verified = held2 and conc2 and (conf2 >= 0.55)
                    final_conf, final_reason = conf2, r2

                total_tok += tok_used
                pred = 1 if verified else 0
                verdict = f"[{tier_tag}] {final_reason} (conf={final_conf:.2f})"

                others = []
                for otid, (obbs, ots) in rec["all_tracks_meta"].items():
                    if otid == tid:
                        continue
                    ni = int(np.argmin(np.abs(ots - rec["best_peak_ts"])))
                    if abs(float(ots[ni]) - rec["best_peak_ts"]) <= 0.5:
                        others.append((otid, obbs[ni]))
                scene_img = _draw_scene_highlight(frames_4[peak_slot], tid, bboxes_4[peak_slot], others, sc, appearance, verified)
                scene_path = assets_dir / f"{stem}_scene.jpg"
                cv2.imwrite(str(scene_path), scene_img)
                scene_rel = f"dashboard_v5/assets/{scene_path.name}"

                timeline.extend(
                    [
                        f"00:{ts_4[0]:04.1f} — BEFORE: Person #{tid} ({appearance}) near shelf",
                        f"00:{ts_4[1]:04.1f} — GRAB: Max wrist-velocity interaction frame",
                        f"00:{rec['best_peak_ts']:04.1f} — PEAK: Stage 1 sc={sc:.3f} -> {tier_tag} ({tok_used} tok) -> {'CONFIRMED' if verified else 'REJECTED'}",
                    ]
                )
                print(
                    f"  [v8.5|{tier_tag}] {stem:22s} | GT={rec['cls_name']:11s} | sc={sc:.3f} | "
                    f"pred={'THEFT' if pred else 'NORM ':5s} | tok={tok_used:4d} | {final_reason}",
                    flush=True,
                )
        else:
            timeline.append(f"00:{rec['best_peak_ts']:04.1f} — Tier-0 ONNX sc={sc:.3f} (< {s1_thresh}); skipped VLM (0 tok)")

        y_pred.append(pred)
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

    fp_cnt = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    acc = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / max(len(y_true), 1)
    tok_hr = round(total_tok / hours, 1)

    versions = [
        {
            "version": "v0_naive_vlm",
            "description": f"No Stage 1; full-res every 2s (~${_cost_mo(v0_tok_hr)}/cam/mo)",
            "roc_auc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "false_alarms": 0,
            "vlm_calls": v0_calls, "total_tokens": v0_tokens, "tokens_per_cctv_hour": v0_tok_hr, "savings_vs_v0_pct": 0.0,
        },
        {
            "version": "v5_cpu_old_vlm",
            "description": f"CPU Pose-Only + old prompt (~${_cost_mo(352767.6)}/cam/mo)",
            "roc_auc": 0.572, "precision": 0.0, "recall": 0.0, "f1": 0.0, "false_alarms": 1,
            "vlm_calls": 16, "total_tokens": 10877, "tokens_per_cctv_hour": 352767.6, "savings_vs_v0_pct": 73.25,
        },
        {
            "version": "v8_pose_som",
            "description": f"GPU Pose + Leading SoM Prompt + 3-Tier (~${_cost_mo(264973.0)}/cam/mo)",
            "roc_auc": 0.579, "precision": 0.625, "recall": 0.385, "f1": 0.476, "false_alarms": 3,
            "vlm_calls": 15, "total_tokens": 8170, "tokens_per_cctv_hour": 264973.0, "savings_vs_v0_pct": 79.90,
        },
        {
            "version": "v8.5_research_som",
            "description": f"Hybrid Wide+Zoom + Before/Grab/Peak/After + Neutral 2-Factor (T1={t1_calls}, T2={t2_calls}; ~${_cost_mo(tok_hr)}/cam/mo)",
            "roc_auc": round(float(roc_auc_score(y_true, y_scores)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "false_alarms": fp_cnt,
            "vlm_calls": t1_calls + t2_calls,
            "total_tokens": total_tok,
            "tokens_per_cctv_hour": tok_hr,
            "savings_vs_v0_pct": round((1.0 - total_tok / max(v0_tokens, 1)) * 100.0, 2),
        },
    ]

    print("\n" + "=" * 116)
    print(f"{'Version':18s} | {'AUC':5s} | {'Prec':5s} | {'Rec':5s} | {'F1':5s} | {'FP':2s} | {'Calls':5s} | {'Tokens':7s} | {'Tok/Hr':9s} | {'$/Cam/Mo':8s} | {'Save vs v0':10s}")
    print("-" * 116)
    for m in versions:
        auc_s = f"{m['roc_auc']:.3f}" if m["roc_auc"] > 0 else " n/a "
        pr_s = f"{m['precision']:.3f}" if m["roc_auc"] > 0 else " n/a "
        rc_s = f"{m['recall']:.3f}" if m["roc_auc"] > 0 else " n/a "
        f1_s = f"{m['f1']:.3f}" if m["roc_auc"] > 0 else " n/a "
        cmo = _cost_mo(m["tokens_per_cctv_hour"])
        print(
            f"{m['version']:18s} | {auc_s:5s} | {pr_s:5s} | {rc_s:5s} | {f1_s:5s} | {m['false_alarms']:2d} | "
            f"{m['vlm_calls']:5d} | {m['total_tokens']:7d} | {m['tokens_per_cctv_hour']:9.1f} | ${cmo:6.2f}  | {m['savings_vs_v0_pct']:9.2f}%"
        )
    print("=" * 116)
    print(f"v8.5 Overall Accuracy: {acc * 100:.1f}% ({sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)}/{len(y_true)})", flush=True)

    order = {"confirmed_theft": 0, "rejected_fp": 1, "false_positive": 2, "missed_theft": 3, "skipped_normal": 4}
    incidents.sort(key=lambda x: (order.get(x["status_bucket"], 9), -x["stage1_score"]))
    ds_info = {"test_clips": len(clip_records), "pos_clips": sum(y_true), "neg_clips": len(y_true) - sum(y_true)}
    dash_path = RESULTS_DIR / "dashboard.html"
    _render_dashboard_html(versions, incidents, dash_path, ds_info)
    (out_dir / "v8_5_summary.json").write_text(json.dumps({"versions": versions, "incidents": incidents}, indent=2), encoding="utf-8")
    print(f"[v8.5] Dashboard updated -> {dash_path}", flush=True)


if __name__ == "__main__":
    main()
