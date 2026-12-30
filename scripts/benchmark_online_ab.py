"""Exact apples-to-apples Online A/B Benchmark across Simuletic HD, Omarelg 2024, and DCSASS 240p."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DATA_DIR, PipelineConfig, RESULTS_DIR
from run_live import run_stream
from src.pose_tracker import PoseTracker
from src.theft_model import TheftScorerONNX
from src.vadclip_scorer import VadCLIPScorer
from src.vlm_verifier import TokenOptimizedVLMVerifier


def load_benchmark_sets() -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    # 1. Simuletic HD (8 clips: 4 shoplifting + 4 matched normal)
    sim_vids = sorted(
        v for v in (DATA_DIR / "simuletic" / "videos").glob("*.mp4")
        if "annotated" not in v.stem.lower() and "showcase" not in v.stem.lower()
    )
    sim_clips = [(v, 0 if v.stem.lower().startswith("not_") else 1) for v in sim_vids]

    cache = Path.home() / ".cache" / "kagglehub" / "datasets"

    # 2. Omarelg 2024 (exact same 16 balanced clips as v12 baseline)
    om_root = cache / "omarelg" / "shoplifting-videos-dataset" / "versions" / "1"
    om_shop_all = sorted([p for p in om_root.rglob("*.mp4") if "non" not in p.parent.name.lower() and "_n_" not in p.stem.lower()])
    om_norm_all = sorted([p for p in om_root.rglob("*.mp4") if "non" in p.parent.name.lower() or "_n_" in p.stem.lower()])
    om_s = [om_shop_all[i] for i in np.linspace(0, len(om_shop_all) - 1, 8).astype(int)]
    om_n = [om_norm_all[i] for i in np.linspace(0, len(om_norm_all) - 1, 8).astype(int)]
    om_clips = [(p, 1) for p in om_s] + [(p, 0) for p in om_n]

    # 3. DCSASS 240p (exact same 16 balanced clips as v12 baseline)
    dcs_root = cache / "mateohervas" / "dcsass-dataset" / "versions" / "1"
    vidx = {p.stem: p for p in dcs_root.rglob("*") if p.suffix.lower() in {".mp4", ".avi"} and "shoplifting" in str(p).lower()}
    dcs_shop, dcs_norm = [], []
    for cp in dcs_root.rglob("*Shoplifting*.csv"):
        with open(cp, "r", encoding="utf-8", errors="ignore") as f:
            for row in csv.reader(f):
                if len(row) < 3 or row[2].strip() not in ("0", "1"):
                    continue
                src = vidx.get(Path(row[0].strip()).stem)
                if src is None:
                    continue
                if row[2].strip() == "1" and src not in dcs_shop:
                    dcs_shop.append(src)
                elif row[2].strip() == "0" and src not in dcs_norm:
                    dcs_norm.append(src)
        break
    dcs_s = [dcs_shop[i] for i in np.linspace(0, len(dcs_shop) - 1, 8).astype(int)]
    dcs_n = [dcs_norm[i] for i in np.linspace(0, len(dcs_norm) - 1, 8).astype(int)]
    dcs_clips = [(p, 1) for p in dcs_s] + [(p, 0) for p in dcs_n]

    return sim_clips, om_clips, dcs_clips


def eval_online(name: str, clips: List[Tuple[Path, int]], cfg, tracker, scorer, vadclip, vlm_model: str | None = None) -> dict:
    y_true, y_pred = [], []
    tot_tok = tot_v0_tok = 0
    tot_sec = 0.0
    print(f"\n=== ONLINE BENCHMARK: {name} ({len(clips)} clips) ===", flush=True)
    for vp, y in clips:
        cap = cv2.VideoCapture(str(vp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 100
        cap.release()
        dur = min(n / max(fps, 1.0), 15.0)
        tot_sec += dur
        tot_v0_tok += max(1, int(dur / 2.0)) * 865

        verifier = TokenOptimizedVLMVerifier(backend="gemini", model=vlm_model, max_output_tokens=105)
        verified_flag = [False]
        orig_verify = verifier.verify

        def wrapped_verify(*a, **kw):
            r = orig_verify(*a, **kw)
            if r.verified:
                verified_flag[0] = True
            return r

        verifier.verify = wrapped_verify
        run_stream(str(vp), vp.stem, cfg, tracker, scorer, verifier, vadclip=vadclip, show_window=False, max_frames=360)
        tok = verifier.total_input_tokens + verifier.total_output_tokens
        tot_tok += tok
        pred = 1 if verified_flag[0] else 0
        y_true.append(y)
        y_pred.append(pred)
        print(f"  [{'OK  ' if pred == y else 'MISS'}] {vp.stem:26s} | GT={'THEFT' if y else 'NORM ':5s} | Pred={'THEFT' if pred else 'NORM ':5s} | tok={tok:4d}", flush=True)

    mins = max(tot_sec / 60.0, 1e-6)
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    tok_min = tot_tok / mins
    v0_min = tot_v0_tok / mins
    save_pct = (1.0 - tot_tok / max(tot_v0_tok, 1)) * 100.0
    print(
        f"--> {name}: Acc={acc*100:.1f}% | Prec={prec:.3f} | Rec={rec:.3f} | F1={f1:.3f} | FP={fp} | "
        f"Tok/Min={tok_min:.0f} vs {v0_min:.0f} (Save={save_pct:.1f}%)",
        flush=True,
    )
    return {
        "name": name,
        "clips": len(clips),
        "acc": round(acc * 100, 1),
        "prec": round(prec, 3),
        "rec": round(rec, 3),
        "f1": round(f1, 3),
        "fp": fp,
        "tok_min": round(tok_min),
        "v0_min": round(v0_min),
        "save_pct": round(save_pct, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="run", help="Label for saved JSON summary")
    parser.add_argument("--model", default=None, help="Optional Gemini model override")
    args = parser.parse_args()

    sim_clips, om_clips, dcs_clips = load_benchmark_sets()
    cfg = PipelineConfig(pose_model="yolo11n-pose.pt", det_conf=0.35, imgsz=640, target_fps=10.0, vlm_backend="gemini")
    tracker = PoseTracker(model_name=cfg.pose_model, conf=cfg.det_conf, imgsz=cfg.imgsz)
    scorer = TheftScorerONNX(cfg.onnx_model_path, window_size=cfg.window_size)
    vadclip = VadCLIPScorer(cfg.vadclip_onnx_path)

    t0 = time.time()
    out = {
        "tag": args.tag,
        "vlm_model": args.model or "env-default",
        "results": [
            eval_online("SIMULETIC_HD", sim_clips, cfg, tracker, scorer, vadclip, vlm_model=args.model),
            eval_online("OMARELG_2024", om_clips, cfg, tracker, scorer, vadclip, vlm_model=args.model),
            eval_online("DCSASS_240p", dcs_clips, cfg, tracker, scorer, vadclip, vlm_model=args.model),
        ],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = RESULTS_DIR / f"ab_online_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
