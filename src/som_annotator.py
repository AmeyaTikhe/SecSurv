"""Clean, Staff-Aware 2x2 Visual Prompting Grid (Full-Scene Context + Focused Action Tiles).

Tile #1 (1:SCENE):  Full uncropped store view with RED box on target person — lets the VLM
                    immediately distinguish store staff (behind counter / on ladder) from customers,
                    and see wide actions like counter-vaults or accomplice handoffs.
Tiles #2-#4:        Chronological focused crops (2:BEFORE, 3:DURING, 4:AFTER) with RED box + Auto-CLAHE.
"""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from .enhance import enhance_low_light


def _make_full_scene_tile(frame: np.ndarray, bbox: np.ndarray, label: str, tile_size: int = 256) -> np.ndarray:
    """Full uncropped store frame resized to tile_size with a crisp RED box on ONLY the target person."""
    frame = enhance_low_light(frame)
    h, w = frame.shape[:2]
    sx, sy = tile_size / max(w, 1), tile_size / max(h, 1)
    tile = cv2.resize(frame, (tile_size, tile_size), interpolation=cv2.INTER_AREA)

    x1, y1, x2, y2 = bbox.astype(float)
    tx1, ty1 = int(np.clip(x1 * sx, 2, tile_size - 3)), int(np.clip(y1 * sy, 2, tile_size - 3))
    tx2, ty2 = int(np.clip(x2 * sx, 2, tile_size - 3)), int(np.clip(y2 * sy, 2, tile_size - 3))
    cv2.rectangle(tile, (tx1, ty1), (tx2, ty2), (0, 0, 255), 2)

    cv2.rectangle(tile, (0, 0), (144, 22), (10, 14, 22), -1)
    cv2.putText(tile, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 255), 1, cv2.LINE_AA)
    return tile


def _make_target_tile(
    frame: np.ndarray,
    bbox: np.ndarray,
    label: str,
    tile_size: int = 256,
    padding: float = 0.55,
) -> np.ndarray:
    """Focused crop around target person (+context & Auto-CLAHE) with crisp RED box."""
    frame = enhance_low_light(frame)
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox.astype(float)
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx1 = max(0, int(x1 - bw * padding))
    cy1 = max(0, int(y1 - bh * padding))
    cx2 = min(w, int(x2 + bw * padding))
    cy2 = min(h, int(y2 + bh * padding))

    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = frame
        cx1, cy1 = 0, 0

    ch, cw = crop.shape[:2]
    sx, sy = tile_size / max(cw, 1), tile_size / max(ch, 1)
    tile = cv2.resize(crop, (tile_size, tile_size), interpolation=cv2.INTER_AREA)

    tx1 = int(np.clip((x1 - cx1) * sx, 2, tile_size - 3))
    ty1 = int(np.clip((y1 - cy1) * sy, 2, tile_size - 3))
    tx2 = int(np.clip((x2 - cx1) * sx, 2, tile_size - 3))
    ty2 = int(np.clip((y2 - cy1) * sy, 2, tile_size - 3))
    cv2.rectangle(tile, (tx1, ty1), (tx2, ty2), (0, 0, 255), 2)

    cv2.rectangle(tile, (0, 0), (144, 22), (10, 14, 22), -1)
    cv2.putText(tile, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 255), 1, cv2.LINE_AA)
    return tile


def build_hybrid_som_grid(
    frames: List[np.ndarray],
    bboxes: List[np.ndarray],
    timestamps: List[float],
    keypoints_list: Optional[List[Optional[np.ndarray]]] = None,
    grid_size: int = 512,
) -> np.ndarray:
    """Build a 2x2 Staff-Aware Visual Prompt Grid (0 extra tokens):
      Tile #1 (1:SCENE):  Full uncropped store view (identifies staff behind counter vs customers!)
      Tiles #2-#4:        Focused chronological crops (2:BEFORE, 3:DURING, 4:AFTER) with RED box.
    """
    tile_sz = grid_size // 2
    canvas = np.zeros((tile_sz * 2, tile_sz * 2, 3), dtype=np.uint8)
    if not frames:
        return canvas

    n = len(frames)
    idxs = [0, min(1, n - 1), min(2, n - 1), min(3, n - 1)] if n >= 4 else np.linspace(0, n - 1, 4).astype(int).tolist()

    # Tile #1: Full scene context (shows counter/staff layout + wide motions)
    canvas[0:tile_sz, 0:tile_sz] = _make_full_scene_tile(
        frames[idxs[0]], bboxes[idxs[0]], f"1:SCENE {timestamps[idxs[0]]:3.1f}s", tile_sz
    )
    # Tiles #2-#4: Focused chronological zoom on suspect
    specs = [
        (idxs[1], 0, tile_sz, f"2:BEFORE {timestamps[idxs[1]]:3.1f}s"),
        (idxs[2], tile_sz, 0, f"3:DURING {timestamps[idxs[2]]:3.1f}s"),
        (idxs[3], tile_sz, tile_sz, f"4:AFTER {timestamps[idxs[3]]:3.1f}s"),
    ]
    for fi, r, c, lbl in specs:
        canvas[r : r + tile_sz, c : c + tile_sz] = _make_target_tile(
            frames[fi], bboxes[fi], lbl, tile_size=tile_sz, padding=0.55
        )

    cv2.line(canvas, (tile_sz, 0), (tile_sz, tile_sz * 2), (40, 55, 80), 2)
    cv2.line(canvas, (0, tile_sz), (tile_sz * 2, tile_sz), (40, 55, 80), 2)
    return canvas


build_som_comic_strip = build_hybrid_som_grid
