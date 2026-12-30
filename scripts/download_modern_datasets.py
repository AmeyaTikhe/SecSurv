"""Download and organize both modern HD CCTV shoplifting datasets from Kaggle:
  1. simuletic/cctv-shoplifting-detection-dataset-yolo-and-vlm -> data/simuletic/
  2. omarelg/shoplifting-videos-dataset (2024 Shop DataSet)    -> data/omarelg/
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import DATA_DIR  # noqa: E402

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}


def main() -> None:
    load_dotenv(ROOT / ".env")
    tok = os.getenv("KAGGLE_API_TOKEN", "").strip()
    if tok:
        os.environ["KAGGLE_API_TOKEN"] = tok

    import kagglehub

    # 1. Simuletic (HD electronics store + frame-level VLM JSON labels)
    print("[1/2] Downloading simuletic/cctv-shoplifting-detection-dataset-yolo-and-vlm...", flush=True)
    sim_src = Path(kagglehub.dataset_download("simuletic/cctv-shoplifting-detection-dataset-yolo-and-vlm"))
    sim_dst = DATA_DIR / "simuletic"
    (sim_dst / "videos").mkdir(parents=True, exist_ok=True)
    (sim_dst / "labels").mkdir(parents=True, exist_ok=True)

    sim_vids = sim_lbls = 0
    for p in sim_src.rglob("*"):
        if p.suffix.lower() in VIDEO_EXTS:
            shutil.copy2(p, sim_dst / "videos" / p.name)
            sim_vids += 1
        elif p.suffix.lower() == ".json" and "vlm" in p.name.lower():
            shutil.copy2(p, sim_dst / "labels" / p.name)
            sim_lbls += 1
    print(f"[1/2] Simuletic ready: {sim_vids} videos, {sim_lbls} VLM JSON labels -> {sim_dst}", flush=True)

    # 2. Omarelg (2024 704x576 IP-camera Shop DataSet)
    print("[2/2] Downloading omarelg/shoplifting-videos-dataset...", flush=True)
    om_src = Path(kagglehub.dataset_download("omarelg/shoplifting-videos-dataset"))
    om_dst = DATA_DIR / "omarelg"
    (om_dst / "shoplifting").mkdir(parents=True, exist_ok=True)
    (om_dst / "normal").mkdir(parents=True, exist_ok=True)

    om_shop = om_norm = 0
    for p in om_src.rglob("*"):
        if p.suffix.lower() not in VIDEO_EXTS:
            continue
        parent_l = p.parent.name.lower()
        if "non" in parent_l or "_n_" in p.stem.lower():
            dst = om_dst / "normal" / p.name
            if not dst.exists():
                shutil.copy2(p, dst)
            om_norm += 1
        else:
            dst = om_dst / "shoplifting" / p.name
            if not dst.exists():
                shutil.copy2(p, dst)
            om_shop += 1
    print(f"[2/2] Omarelg ready: shoplifting={om_shop}, normal={om_norm} -> {om_dst}", flush=True)


if __name__ == "__main__":
    main()
