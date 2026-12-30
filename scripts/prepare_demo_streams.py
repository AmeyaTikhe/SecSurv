"""Stitch consecutive DCSASS clips from unseen test stores into smooth 20-35s continuous CCTV streams."""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import DATA_DIR  # noqa: E402

DCSASS_DIR = DATA_DIR / "dcsass"
DEMO_DIR = DATA_DIR / "demo_streams"


def _parse_clip(p: Path) -> Tuple[str, int]:
    m = re.match(r"^(Shoplifting\d+_x264)_(\d+)$", p.stem, flags=re.IGNORECASE)
    if m:
        return m.group(1), int(m.group(2))
    return p.stem, 0


def main() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads((DATA_DIR / "dcsass_splits.json").read_text(encoding="utf-8"))
    # Identify which store cameras are in the unseen held-out test split
    test_stores = set()
    for npz_str, _ in splits["test"]:
        store, _ = _parse_clip(Path(npz_str))
        test_stores.add(store.lower())

    # Collect all clips (shoplifting + normal) belonging to those unseen test stores
    by_store: Dict[str, List[Tuple[int, str, Path]]] = defaultdict(list)
    for cls_name in ("shoplifting", "normal"):
        for p in (DCSASS_DIR / cls_name).glob("*.mp4"):
            store, seq_num = _parse_clip(p)
            if store.lower() in test_stores:
                by_store[store].append((seq_num, cls_name, p))

    created = []
    for store, items in sorted(by_store.items()):
        items.sort(key=lambda x: x[0])
        # Pick a contiguous window around the first shoplifting clip (up to 6 consecutive clips = ~24s)
        shop_positions = [i for i, (_, c, _) in enumerate(items) if c == "shoplifting"]
        if not shop_positions:
            continue
        first_s = shop_positions[0]
        start = max(0, first_s - 1)
        window = items[start : start + 6]
        if len(window) < 2:
            continue

        out_path = DEMO_DIR / f"{store}_continuous.mp4"
        cap0 = cv2.VideoCapture(str(window[0][2]))
        fps = cap0.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap0.release()

        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        total_f = 0
        shop_count = sum(1 for _, c, _ in window if c == "shoplifting")
        for _, _, vp in window:
            cap = cv2.VideoCapture(str(vp))
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                if fr.shape[1] != w or fr.shape[0] != h:
                    fr = cv2.resize(fr, (w, h))
                writer.write(fr)
                total_f += 1
            cap.release()
        writer.release()
        dur = total_f / max(fps, 1.0)
        created.append((out_path.name, dur, shop_count, len(window)))
        print(f"[demo] Created {out_path.name:30s} | {dur:4.1f}s ({shop_count}/{len(window)} theft segments)")

    print(f"[demo] Ready: {len(created)} continuous unseen-store CCTV streams in {DEMO_DIR}")


if __name__ == "__main__":
    main()
