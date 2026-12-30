"""SecSurv Live Control-Room Monitor — Clean Split-Screen UI with Red-Box VLM Verification.

Left pane:  Live CCTV / Webcam / Continuous unseen-store test streams with clean 3-state tracking
            (Green = Normal | Amber = Stage-1 Checking | Red = VLM Confirmed Theft).
Right pane: Live Token-Savings Meter + Latest Incident Card (Suspect Mugshot + Exact 2x2 Red-Box Grid
            Sent to VLM + Plain-English Verdict) + Alert Log.
"""
from __future__ import annotations

import argparse
import sys
import textwrap
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import DATA_DIR, PipelineConfig, RESULTS_DIR
from src.explain import describe_suspect_clothing, explain_pose_window
from src.ingest import VideoStreamReader
from src.pose_tracker import PoseTracker, extract_frame_pose_features
from src.som_annotator import build_hybrid_som_grid
from src.theft_model import TheftScorerONNX
from src.vadclip_scorer import VadCLIPScorer
from src.vlm_verifier import TokenOptimizedVLMVerifier, crop_person

DEMO_DIR = DATA_DIR / "demo_streams"


def _kinematic_concealment_score(win: np.ndarray) -> float:
    """Generalized zero-token kinematic cue: wrist-near-waist/torso + active wrist motion."""
    if len(win) < 5:
        return 0.0
    lw_hip = np.minimum(win[:, 51], win[:, 52])
    rw_hip = np.minimum(win[:, 55], win[:, 56])
    w_torso = np.minimum(win[:, 53], win[:, 57])
    min_dist = float(np.min(np.minimum(np.minimum(lw_hip, rw_hip), w_torso)))
    wrist_vel = float(np.max(np.linalg.norm(win[:, 61:63], axis=1) + np.linalg.norm(win[:, 63:65], axis=1)))
    if min_dist < 0.36 and wrist_vel > 0.25:
        return 0.50
    if min_dist < 0.45 and wrist_vel > 0.35:
        return 0.35
    return 0.0


def _draw_corner_box(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: tuple, thickness: int = 3) -> None:
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    L = max(10, min(24, (x2 - x1) // 4, (y2 - y1) // 4))
    for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (cx, cy), (cx + dx * L, cy), color, thickness + 1)
        cv2.line(img, (cx, cy), (cx, cy + dy * L), color, thickness + 1)


def _render_sidebar(
    height: int,
    width: int,
    tokens_used: int,
    naive_tokens: int,
    vlm_calls: int,
    latest_incident: Optional[dict],
    alert_log: List[str],
) -> np.ndarray:
    panel = np.full((height, width, 3), (18, 22, 32), dtype=np.uint8)
    cv2.line(panel, (0, 0), (0, height), (45, 60, 85), 2)

    # Header
    cv2.putText(panel, "SECSURV CONTROL ROOM", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (56, 189, 248), 2, cv2.LINE_AA)
    cv2.line(panel, (14, 38), (width - 14, 38), (45, 60, 85), 1)

    # Token Economy Box (includes Tokens/Min!)
    saved_pct = (1.0 - tokens_used / max(naive_tokens, 1)) * 100.0 if naive_tokens > 0 else 100.0
    cv2.rectangle(panel, (12, 48), (width - 12, 114), (25, 34, 50), -1)
    cv2.putText(panel, f"TOKEN SAVINGS: {max(0.0, saved_pct):5.1f}%", (22, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (74, 222, 128), 2, cv2.LINE_AA)
    cv2.putText(panel, f"Used: {tokens_used:,} tok  |  Naive: {naive_tokens:,} tok", (22, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (185, 200, 220), 1, cv2.LINE_AA)
    cv2.putText(panel, f"VLM Calls: {vlm_calls}  (Stage 1 skips normal)", (22, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (140, 160, 185), 1, cv2.LINE_AA)

    y = 132
    if latest_incident is not None:
        is_conf = latest_incident["confirmed"]
        head_col = (0, 0, 210) if is_conf else (0, 130, 200)
        head_txt = f"CONFIRMED THEFT: PERSON #{latest_incident['tid']}" if is_conf else f"VLM CHECK: PERSON #{latest_incident['tid']} (CLEARED)"
        cv2.rectangle(panel, (12, y), (width - 12, y + 26), head_col, -1)
        cv2.putText(panel, head_txt, (18, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        y += 32

        # Show Suspect Mugshot + Exact 2x2 Red-Box Grid side-by-side!
        grid_img = latest_incident.get("grid")
        mug_img = latest_incident.get("mugshot")
        box_h = 195
        if mug_img is not None and mug_img.size > 0:
            mw = 115
            mug_r = cv2.resize(mug_img, (mw, box_h), interpolation=cv2.INTER_AREA)
            panel[y : y + box_h, 12 : 12 + mw] = mug_r
            cv2.rectangle(panel, (12, y), (12 + mw, y + box_h), (0, 0, 255) if is_conf else (0, 180, 255), 1)
        if grid_img is not None and grid_img.size > 0:
            gw = width - 148
            grid_r = cv2.resize(grid_img, (gw, box_h), interpolation=cv2.INTER_AREA)
            panel[y : y + box_h, 136 : 136 + gw] = grid_r
        y += box_h + 16

        cv2.putText(panel, f"Who: {latest_incident['appearance']}  @ t={latest_incident['ts']:.1f}s", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (56, 189, 248), 1, cv2.LINE_AA)
        y += 18
        for line in textwrap.wrap(f"VLM: {latest_incident['verdict']}", width=44)[:3]:
            cv2.putText(panel, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (253, 224, 71), 1, cv2.LINE_AA)
            y += 17
        y += 8
    else:
        cv2.putText(panel, "Monitoring live feed...", (14, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (140, 160, 185), 1, cv2.LINE_AA)
        cv2.putText(panel, "No confirmed incidents yet.", (14, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (110, 130, 155), 1, cv2.LINE_AA)
        y += 70

    # Incident Log
    cv2.line(panel, (12, y), (width - 12, y), (45, 60, 85), 1)
    y += 18
    cv2.putText(panel, "INCIDENT LOG", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (148, 163, 184), 1, cv2.LINE_AA)
    y += 18
    for entry in alert_log[-5:]:
        if y > height - 10:
            break
        col = (120, 140, 255) if "THEFT" in entry else (160, 180, 200)
        cv2.putText(panel, entry[:48], (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, col, 1, cv2.LINE_AA)
        y += 17

    return panel


def run_stream(
    source: str,
    title: str,
    cfg: PipelineConfig,
    tracker: PoseTracker,
    scorer: TheftScorerONNX,
    verifier: TokenOptimizedVLMVerifier,
    vadclip: Optional[VadCLIPScorer] = None,
    show_window: bool = True,
    max_frames: Optional[int] = None,
    playback_ms: int = 33,
    video_writer: Optional[cv2.VideoWriter] = None,
) -> bool:
    tracker.reset()
    verifier.reset_cooldowns()
    if vadclip is not None:
        vadclip.reset()
    # Read full smooth FPS for display (25-30 FPS); run YOLO every 3rd frame, VadCLIP every 10th frame, & VLM async!
    is_live_cam = str(source).lower() == "webcam" or str(source).isdigit() or str(source).lower().startswith("rtsp://")
    reader = VideoStreamReader(source, target_fps=30.0)

    feats_by_track: Dict[int, Deque[np.ndarray]] = {}
    history_by_track: Dict[int, Deque[Tuple[np.ndarray, np.ndarray, float]]] = {}
    prev_state: Dict[int, Optional[np.ndarray]] = {}
    ema_scores: Dict[int, float] = {}
    consec_hits: Dict[int, int] = {}
    seen: Dict[int, int] = {}
    track_status: Dict[int, dict] = {}
    last_obs_list = []
    scene_vadclip_score = 0.0

    # Async VLM worker + global camera-level rate gate
    vlm_pool = ThreadPoolExecutor(max_workers=1)
    pending_future: Optional[Tuple[Future, dict]] = None
    last_global_vlm_ts = -999.0
    min_global_vlm_interval = 5.0  # Max 1 VLM call per 5s per camera -> high savings + catches multi-person theft!

    latest_incident: Optional[dict] = None
    alert_log: List[str] = []
    out_dir = RESULTS_DIR / "live_grids"

    print(f"\n[live] Stream: {title} ({source})")
    if show_window:
        print("       Controls: [Space] Pause  |  [n] Next stream  |  [q] Quit")

    try:
        for pkt in reader.frames(max_frames=max_frames):
            # Poll completed async VLM call without ever blocking video playback
            if pending_future is not None and pending_future[0].done():
                fut, meta = pending_future
                pending_future = None
                try:
                    res = fut.result()
                    tok = res.est_input_tokens + res.est_output_tokens
                    tid_m = meta["tid"]
                    is_staff_m = "|STAFF]" in res.reason
                    track_status[tid_m] = {
                        "confirmed": res.verified,
                        "is_staff": is_staff_m,
                        "last_call_ts": meta["ts"],
                        "verdict": res.reason,
                        "appearance": meta["appearance"],
                        "peak_score": meta["sc"],
                    }
                    # Only pop up the large Incident Card on CONFIRMED THEFT (never flash a misleading CLEAR card during an active theft!)
                    if res.verified:
                        latest_incident = {
                            "tid": tid_m,
                            "ts": meta["ts"],
                            "confirmed": True,
                            "appearance": meta["appearance"],
                            "verdict": res.reason,
                            "grid": meta["grid"],
                            "mugshot": meta["mugshot"],
                        }
                    tag_str = "THEFT" if res.verified else ("STAFF" if is_staff_m else "CLEAR")
                    # Don't let a STAFF clearance block checking an actual customer stealing 2s later!
                    if is_staff_m:
                        last_global_vlm_ts = meta["ts"] - (min_global_vlm_interval - 1.5)
                    alert_log.append(f"t={meta['ts']:4.1f}s | #{tid_m} [{tag_str}] {res.reason}")
                    print(f"  [{tag_str:5s}] t={meta['ts']:4.1f}s | Person #{tid_m} ({meta['appearance']}) | sc={meta['sc']:.2f} | tok={tok} | {res.reason}")
                except Exception as exc:
                    print(f"  [VLM-ERR] {exc}")

            # Run YOLO-Pose every 3rd frame (~10 Hz inference) while displaying smooth 30 FPS video!
            if pkt.frame_idx % 3 == 0 or not last_obs_list:
                last_obs_list = tracker.track_frame(pkt.frame)
                run_infer = True
            else:
                run_infer = False

            # Run Person-Cropped VadCLIP v2 semantic gate every 10th frame (~3 Hz on CPU = smooth!)
            if vadclip is not None and vadclip.ready and pkt.frame_idx % 10 == 0:
                if last_obs_list:
                    main_obs = max(last_obs_list, key=lambda o: (o.bbox[2] - o.bbox[0]) * (o.bbox[3] - o.bbox[1]))
                    vc_in = crop_person(pkt.frame, main_obs.bbox, padding=0.40)
                else:
                    vc_in = pkt.frame
                scene_vadclip_score = vadclip.push_and_score(vc_in)

            pane_w, pane_h = 860, 580
            raw_h, raw_w = pkt.frame.shape[:2]
            scale = min(pane_w / max(raw_w, 1), pane_h / max(raw_h, 1))
            nw, nh = int(raw_w * scale), int(raw_h * scale)
            resized = cv2.resize(pkt.frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
            vis = np.zeros((pane_h, pane_w, 3), dtype=np.uint8)
            ox, oy = (pane_w - nw) // 2, (pane_h - nh) // 2
            vis[oy : oy + nh, ox : ox + nw] = resized

            for obs in last_obs_list:
                # Filter out phantom/clothing-rack detections: require >= 6 confident human keypoints!
                if int(np.sum(obs.keypoints[:, 2] > 0.30)) < 6:
                    continue
                tid = obs.track_id
                sc = ema_scores.get(tid, 0.0)
                if run_infer:
                    buf = feats_by_track.setdefault(tid, deque(maxlen=cfg.window_size))
                    hbuf = history_by_track.setdefault(tid, deque(maxlen=45))
                    fvec, prev_state[tid] = extract_frame_pose_features(obs.bbox, obs.keypoints, prev_state.get(tid))
                    buf.append(fvec)
                    seen[tid] = seen.get(tid, 0) + 1
                    hbuf.append((pkt.frame, obs.bbox.copy(), pkt.timestamp_sec))

                    if len(buf) >= 6 and seen[tid] % 2 == 0:
                        win = np.stack(list(buf), axis=0)
                        ml_sc = scorer.score_window(win) if scorer.ready else 0.0
                        kin_sc = _kinematic_concealment_score(win)
                        raw_sc = max(ml_sc, kin_sc)
                        sc = raw_sc if sc == 0.0 else (0.65 * raw_sc + 0.35 * sc)
                        ema_scores[tid] = sc
                        consec_hits[tid] = (consec_hits.get(tid, 0) + 1) if sc >= cfg.stage1_threshold else 0

                    # Ignore static background/mannequin tracks (must move >= 10px across history!)
                    h_pts = np.array([[0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])] for _, b, _ in hbuf])
                    track_disp = float(np.max(np.linalg.norm(h_pts - h_pts[0], axis=1))) if len(h_pts) > 1 else 0.0

                    # Dispatch async VLM call: wait >= 2.0s for meaningful context, re-check every 4.0s if still suspicious
                    st = track_status.get(tid)
                    vad_triggered = (vadclip is not None and vadclip.ready and scene_vadclip_score >= cfg.vadclip_threshold)
                    pose_triggered = consec_hits.get(tid, 0) >= 3
                    can_dispatch = (
                        pending_future is None
                        and track_disp >= 10.0
                        and pkt.timestamp_sec >= 2.0
                        and (vad_triggered or pose_triggered)
                        and len(hbuf) >= 10
                        and (pkt.timestamp_sec - last_global_vlm_ts) >= 4.0
                        and (st is None or (not st["confirmed"] and not st.get("is_staff", False) and (pkt.timestamp_sec - st["last_call_ts"]) >= 4.0))
                    )
                    if can_dispatch:
                        last_global_vlm_ts = pkt.timestamp_sec
                        hlist = list(hbuf)
                        idxs = np.linspace(0, len(hlist) - 1, 4).astype(int)
                        f4 = [hlist[i][0] for i in idxs]
                        b4 = [hlist[i][1] for i in idxs]
                        t4 = [hlist[i][2] for i in idxs]
                        grid = build_hybrid_som_grid(f4, b4, t4, grid_size=512)
                        mug = crop_person(f4[-1], b4[-1], padding=0.25)
                        top_c, bot_c = describe_suspect_clothing(mug)
                        appearance = f"{top_c} top, {bot_c} bottoms"
                        cues = explain_pose_window(np.stack(list(buf), axis=0))
                        grid_path = out_dir / f"{Path(source).stem}_id{tid}_{int(pkt.timestamp_sec)}s.jpg"

                        fut = vlm_pool.submit(
                            verifier.verify,
                            tid, pkt.timestamp_sec, sc, [mug],
                            grid_path, cues, grid, True,
                        )
                        pending_future = (fut, {"tid": tid, "ts": pkt.timestamp_sec, "sc": sc, "appearance": appearance, "grid": grid, "mugshot": mug})

                # Clean 4-state box drawing: Blue (Staff), Green (Normal), Amber (Checking), Red (Confirmed Theft)
                x1, y1, x2, y2 = (obs.bbox * scale).astype(int)
                x1, x2 = x1 + ox, x2 + ox
                y1, y2 = y1 + oy, y2 + oy
                st_cur = track_status.get(tid)
                if st_cur and st_cur.get("is_staff", False):
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 180, 0), 2)
                    cv2.putText(vis, f"STAFF #{tid}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 180, 0), 2)
                elif st_cur and st_cur["confirmed"]:
                    _draw_corner_box(vis, x1, y1, x2, y2, (0, 0, 255), thickness=3)
                    cv2.rectangle(vis, (x1, max(0, y1 - 24)), (min(pane_w, x1 + 175), max(22, y1)), (0, 0, 210), -1)
                    cv2.putText(vis, f"THEFT #{tid} ({max(sc, scene_vadclip_score):.2f})", (x1 + 5, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
                elif sc >= cfg.stage1_threshold or scene_vadclip_score >= cfg.vadclip_threshold:
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 190, 255), 2)
                    cv2.putText(vis, f"Check #{tid}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 190, 255), 1)
                else:
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 210, 90), 2)
                    cv2.putText(vis, f"ID #{tid}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 210, 90), 1)

            cv2.rectangle(vis, (0, 0), (pane_w, 32), (12, 16, 24), -1)
            cv2.putText(vis, f"{title}   |   t = {pkt.timestamp_sec:4.1f}s   |   [Space] Pause  [n] Next  [q] Quit", (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 230, 245), 1, cv2.LINE_AA)

            naive_tok = max(1, int(pkt.timestamp_sec / 2.0)) * 865
            used_tok = verifier.total_input_tokens + verifier.total_output_tokens
            sidebar = _render_sidebar(pane_h, 420, used_tok, naive_tok, verifier.total_calls, latest_incident, alert_log)
            combined = np.hstack([vis, sidebar])

            if video_writer is not None:
                video_writer.write(combined)

            if show_window:
                cv2.imshow("SecSurv - Live Control Room", combined)
                key = cv2.waitKey(1 if is_live_cam else playback_ms) & 0xFF
                if key == ord("q"):
                    return False
                if key == ord("n"):
                    return True
                if key == ord(" "):
                    while True:
                        k2 = cv2.waitKey(60) & 0xFF
                        if k2 == ord(" "):
                            break
                        if k2 == ord("q"):
                            return False
                        if k2 == ord("n"):
                            return True
    finally:
        reader.close()
        vlm_pool.shutdown(wait=False)
    return True


def main() -> None:
    cfg_default = PipelineConfig()
    parser = argparse.ArgumentParser(description="SecSurv Split-Screen Live Control Room.")
    parser.add_argument("--source", default="test", help="'test' (Simuletic HD hard-negative pairs), 'webcam', or video/RTSP path.")
    parser.add_argument("--threshold", type=float, default=cfg_default.stage1_threshold)
    parser.add_argument("--vlm", default="gemini", choices=["gemini", "mock", "disabled"], help="Stage 2 VLM backend (default: gemini)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--speed-ms", type=int, default=25)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--save-video", type=str, default=None, help="Optional output MP4 path to record the split-screen Control Room")
    args = parser.parse_args()

    pose_w = "yolo11n-pose.pt" if args.imgsz != 320 else cfg_default.pose_model
    cfg = PipelineConfig(
        pose_model=pose_w, det_conf=0.35, imgsz=args.imgsz,
        target_fps=10.0, stage1_threshold=args.threshold, vlm_backend=args.vlm,
    )
    tracker = PoseTracker(model_name=cfg.pose_model, conf=cfg.det_conf, imgsz=cfg.imgsz)
    scorer = TheftScorerONNX(cfg.onnx_model_path, window_size=cfg.window_size)
    vadclip = VadCLIPScorer(cfg.vadclip_onnx_path)
    verifier = TokenOptimizedVLMVerifier(
        backend=args.vlm,
        grid_size=cfg.vlm_grid_size,
        num_frames=cfg.vlm_num_frames,
        cooldown_sec=cfg.vlm_cooldown_sec,
        max_output_tokens=cfg.vlm_max_output_tokens,
        confirm_threshold=cfg.vlm_confirm_threshold,
    )

    video_writer: Optional[cv2.VideoWriter] = None
    if args.save_video:
        out_mp4 = Path(args.save_video)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        # Combined frame size is (860 + 420) x 580 = 1280 x 580 @ 24 FPS
        video_writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (1280, 580))

    try:
        if args.source.lower() == "test":
            vids = sorted(
                v for v in (DATA_DIR / "simuletic" / "videos").glob("*.mp4")
                if "annotated" not in v.stem.lower() and "showcase" not in v.stem.lower()
            )
            shops = [v for v in vids if not v.stem.lower().startswith("not_")]
            norms = [v for v in vids if v.stem.lower().startswith("not_")]
            feed_items: List[Tuple[str, str]] = []
            for i in range(max(len(shops), len(norms))):
                if i < len(shops):
                    feed_items.append((f"GT:SHOPLIFTING ({shops[i].stem})", str(shops[i])))
                if i < len(norms):
                    feed_items.append((f"GT:NORMAL ({norms[i].stem})", str(norms[i])))

            for tag, vpath in feed_items:
                keep_going = run_stream(
                    vpath, tag, cfg, tracker, scorer, verifier, vadclip=vadclip,
                    show_window=not args.headless, max_frames=args.max_frames,
                    playback_ms=args.speed_ms, video_writer=video_writer,
                )
                if not keep_going:
                    break
        else:
            title = "LAPTOP WEBCAM" if args.source.lower() == "webcam" or args.source.isdigit() else Path(args.source).name
            run_stream(
                args.source, title, cfg, tracker, scorer, verifier, vadclip=vadclip,
                show_window=not args.headless, max_frames=args.max_frames,
                playback_ms=args.speed_ms, video_writer=video_writer,
            )
    finally:
        if video_writer is not None:
            video_writer.release()
            print(f"[live] Saved recording -> {args.save_video}", flush=True)
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
