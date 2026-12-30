"""Download and organize a CCTV shoplifting dataset from Kaggle using KAGGLE_API_TOKEN."""
from __future__ import annotations

import csv
import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import RAW_DATA_DIR  # noqa: E402

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}


def _setup_kaggle_env() -> None:
    load_dotenv(ROOT / ".env")
    token = os.getenv("KAGGLE_API_TOKEN", "").strip()
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token


def download_shoplifting_dataset(max_per_class: int = 80) -> Path:
    """Downloads a compact CCTV shoplifting dataset via kagglehub and organizes into:
       data/raw/shoplifting/
       data/raw/normal/
    """
    _setup_kaggle_env()
    import kagglehub

    # Try clean, compact CCTV shoplifting datasets first (fast download, labeled clips)
    candidates = [
        "kipshidze/shoplifting-video-dataset",
        "mateohervas/dcsass-dataset",
    ]

    ds_path = None
    chosen = None
    for slug in candidates:
        try:
            print(f"[download] Trying Kaggle dataset: {slug} ...")
            ds_path = Path(kagglehub.dataset_download(slug))
            chosen = slug
            print(f"[download] Downloaded {slug} to {ds_path}")
            break
        except Exception as exc:
            print(f"[download] Could not download {slug}: {exc}")

    if ds_path is None:
        raise RuntimeError("Failed to download dataset from Kaggle. Check KAGGLE_API_TOKEN in .env.")

    shop_dir = RAW_DATA_DIR / "shoplifting"
    norm_dir = RAW_DATA_DIR / "normal"
    shop_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)

    # DCSASS has Labels/Shoplifting.csv with columns: clip_name, class, label (0=normal, 1=shoplifting)
    if chosen == "mateohervas/dcsass-dataset":
        label_csvs = list(ds_path.rglob("*Shoplifting*.csv"))
        video_index = {p.stem: p for p in ds_path.rglob("*") if p.suffix.lower() in VIDEO_EXTS}
        if not video_index:
            # Some zips inside DCSASS may not be extracted; check for Shoplifting folder
            print(f"[download] Found {len(video_index)} videos directly in {ds_path}")

        shop_count = 0
        norm_count = 0
        for csv_path in label_csvs:
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) < 3:
                        continue
                    clip_name = row[0].strip()
                    label_str = row[2].strip()
                    if label_str not in ("0", "1"):
                        continue
                    src = video_index.get(Path(clip_name).stem)
                    if src is None:
                        continue
                    if label_str == "1" and shop_count < max_per_class:
                        shutil.copy2(src, shop_dir / src.name)
                        shop_count += 1
                    elif label_str == "0" and norm_count < max_per_class:
                        shutil.copy2(src, norm_dir / src.name)
                        norm_count += 1
        print(f"[download] Organized DCSASS Shoplifting subset: shoplifting={shop_count}, normal={norm_count}")
        return RAW_DATA_DIR

    # Generic folder-based organization fallback
    shop_count = norm_count = 0
    for p in ds_path.rglob("*"):
        if p.suffix.lower() not in VIDEO_EXTS:
            continue
        lower_parts = " ".join(part.lower() for part in p.parts)
        if ("shoplift" in lower_parts or "theft" in lower_parts) and "normal" not in lower_parts:
            if shop_count < max_per_class:
                shutil.copy2(p, shop_dir / p.name)
                shop_count += 1
        elif "normal" in lower_parts or "non" in lower_parts:
            if norm_count < max_per_class:
                shutil.copy2(p, norm_dir / p.name)
                norm_count += 1

    print(f"[download] Organized dataset: shoplifting={shop_count}, normal={norm_count}")
    return RAW_DATA_DIR


if __name__ == "__main__":
    download_shoplifting_dataset()
