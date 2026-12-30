"""Download real-world UCF-Crime / DCSASS Shoplifting CCTV subset from Kaggle."""
from __future__ import annotations

import csv
import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import DATA_DIR  # noqa: E402

DCSASS_DIR = DATA_DIR / "dcsass"
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}


def main() -> None:
    load_dotenv(ROOT / ".env")
    tok = os.getenv("KAGGLE_API_TOKEN", "").strip()
    if tok:
        os.environ["KAGGLE_API_TOKEN"] = tok

    import kagglehub

    print("[dcsass] Downloading mateohervas/dcsass-dataset via kagglehub...", flush=True)
    ds_path = Path(kagglehub.dataset_download("mateohervas/dcsass-dataset"))
    print(f"[dcsass] Downloaded to: {ds_path}", flush=True)

    # Locate Shoplifting label CSV and Shoplifting video clips
    label_csvs = [p for p in ds_path.rglob("*.csv") if "shoplifting" in p.name.lower()]
    print(f"[dcsass] Found label CSVs: {[str(p.name) for p in label_csvs]}", flush=True)

    # Index only videos under Shoplifting folders (or matching Shoplifting in name)
    video_index = {}
    for p in ds_path.rglob("*"):
        if p.suffix.lower() in VIDEO_EXTS and ("shoplifting" in str(p).lower()):
            video_index[p.stem] = p
    print(f"[dcsass] Indexed {len(video_index)} Shoplifting CCTV clips", flush=True)

    shop_dir = DCSASS_DIR / "shoplifting"
    norm_dir = DCSASS_DIR / "normal"
    shop_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)

    shop_count = norm_count = 0
    for csv_path in label_csvs:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 3:
                    continue
                clip_name = Path(row[0].strip()).stem
                label_str = row[2].strip()
                if label_str not in ("0", "1"):
                    continue
                src = video_index.get(clip_name)
                if src is None:
                    continue
                if label_str == "1":
                    dst = shop_dir / src.name
                    if not dst.exists():
                        shutil.copy2(src, dst)
                    shop_count += 1
                else:
                    dst = norm_dir / src.name
                    if not dst.exists():
                        shutil.copy2(src, dst)
                    norm_count += 1

    print(f"[dcsass] Organized real-world CCTV clips: shoplifting={shop_count}, normal={norm_count}", flush=True)
    print(f"[dcsass] Output dir: {DCSASS_DIR}", flush=True)


if __name__ == "__main__":
    main()
