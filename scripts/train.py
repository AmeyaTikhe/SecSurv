"""Train Stage 1 TheftPoseNet on cached pose sequences with video-level train/val/test split."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATA_DIR, MODELS_DIR, POSE_CACHE_DIR, PipelineConfig  # noqa: E402
from src.theft_model import TheftPoseNet, export_to_onnx  # noqa: E402


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _mirror_pose_window(win: np.ndarray) -> np.ndarray:
    """Horizontally flip normalized x-coordinates for free data augmentation."""
    aug = win.copy()
    # Feature layout: [0..33] = 17*(x,y), [34..50] = conf, [51..60] = geom, [61..70] = vel (5*(dx,dy))
    aug[:, 0:34:2] *= -1.0
    aug[:, 60] *= -1.0  # torso lean x
    aug[:, 61:71:2] *= -1.0  # velocity dx
    return aug


def build_windows(
    npz_paths: List[Path],
    label: int,
    window_size: int = 30,
    stride: int = 6,
    augment: bool = False,
) -> Tuple[List[np.ndarray], List[int]]:
    xs: List[np.ndarray] = []
    ys: List[int] = []
    for p in npz_paths:
        data = np.load(p)
        for key in data.files:
            seq = data[key]  # (T, 71)
            if len(seq) < 12:
                continue
            if len(seq) < window_size:
                pad = np.repeat(seq[-1:], window_size - len(seq), axis=0)
                w = np.concatenate([seq, pad], axis=0)
                xs.append(w)
                ys.append(label)
                if augment:
                    xs.append(_mirror_pose_window(w))
                    ys.append(label)
            else:
                for start in range(0, len(seq) - window_size + 1, stride):
                    w = seq[start : start + window_size]
                    xs.append(w)
                    ys.append(label)
                    if augment:
                        xs.append(_mirror_pose_window(w))
                        ys.append(label)
    return xs, ys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    set_seed(42)
    cfg = PipelineConfig()
    shop_files = sorted((POSE_CACHE_DIR / "shoplifting").glob("*.npz"))
    norm_files = sorted((POSE_CACHE_DIR / "normal").glob("*.npz"))
    if not shop_files or not norm_files:
        raise RuntimeError(f"Missing cached poses. shoplifting={len(shop_files)}, normal={len(norm_files)}")

    all_files = shop_files + norm_files
    all_labels = [1] * len(shop_files) + [0] * len(norm_files)

    # Strict video-level 70/15/15 stratified split
    tr_f, tmp_f, tr_y, tmp_y = train_test_split(all_files, all_labels, test_size=0.30, stratify=all_labels, random_state=42)
    va_f, te_f, va_y, te_y = train_test_split(tmp_f, tmp_y, test_size=0.50, stratify=tmp_y, random_state=42)

    splits = {
        "train": [[str(p), int(y)] for p, y in zip(tr_f, tr_y)],
        "val": [[str(p), int(y)] for p, y in zip(va_f, va_y)],
        "test": [[str(p), int(y)] for p, y in zip(te_f, te_y)],
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "splits.json", "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    def _pack(files, labels, augment=False):
        X, Y = [], []
        for p, y in zip(files, labels):
            wx, wy = build_windows([p], y, window_size=cfg.window_size, stride=cfg.window_stride, augment=augment)
            X.extend(wx)
            Y.extend(wy)
        return np.stack(X, axis=0).astype(np.float32), np.array(Y, dtype=np.float32)

    X_tr, y_tr = _pack(tr_f, tr_y, augment=True)
    X_va, y_va = _pack(va_f, va_y, augment=False)
    print(f"[train] Windows: train={len(X_tr)} (pos={int(y_tr.sum())}), val={len(X_va)} (pos={int(y_va.sum())})")

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)), batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TheftPoseNet().to(device)
    pos_weight = torch.tensor([(len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_auc = -1.0
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * len(bx)
        scheduler.step()

        model.eval()
        va_probs, va_true = [], []
        with torch.no_grad():
            for bx, by in va_loader:
                probs = torch.sigmoid(model(bx.to(device))).cpu().numpy()
                va_probs.extend(probs.tolist())
                va_true.extend(by.numpy().tolist())

        auc = roc_auc_score(va_true, va_probs) if len(set(va_true)) > 1 else 0.0
        f1 = f1_score(va_true, [1 if p >= 0.5 else 0 for p in va_probs], zero_division=0)
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), cfg.pt_model_path)

        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"  Epoch {epoch:02d}/{args.epochs} | loss={tr_loss/len(X_tr):.4f} | val_auc={auc:.4f} | val_f1={f1:.4f}")

    # Load best weights and export to ONNX
    model.load_state_dict(torch.load(cfg.pt_model_path, map_location="cpu", weights_only=True))
    export_to_onnx(model, cfg.onnx_model_path, window_size=cfg.window_size)
    print(f"[train] Best val AUC={best_auc:.4f}. Exported ONNX -> {cfg.onnx_model_path}")


if __name__ == "__main__":
    main()
