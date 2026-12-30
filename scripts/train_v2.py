"""Train Upgrade v2: Multi-Scale Focal-Loss TheftPoseNet on the exact same train/val/test split."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATA_DIR, MODELS_DIR, PipelineConfig  # noqa: E402
from src.pose_tracker import FEATURE_DIM  # noqa: E402


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _mirror(win: np.ndarray) -> np.ndarray:
    aug = win.copy()
    aug[:, 0:34:2] *= -1.0
    aug[:, 60] *= -1.0
    aug[:, 61:71:2] *= -1.0
    return aug


def _jitter(win: np.ndarray, sigma: float = 0.015) -> np.ndarray:
    aug = win.copy()
    noise = np.random.normal(0.0, sigma, size=aug[:, :34].shape).astype(np.float32)
    aug[:, :34] += noise
    return aug


def build_windows(
    items: List[list],
    window_size: int = 18,
    stride: int = 3,
    augment: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for npz_str, label in items:
        data = np.load(npz_str)
        for key in data.files:
            seq = data[key]
            if len(seq) < 10:
                continue
            if len(seq) < window_size:
                pad = np.repeat(seq[-1:], window_size - len(seq), axis=0)
                wins = [np.concatenate([seq, pad], axis=0)]
            else:
                wins = [seq[s : s + window_size] for s in range(0, len(seq) - window_size + 1, stride)]
            for w in wins:
                xs.append(w)
                ys.append(label)
                if augment:
                    xs.append(_mirror(w))
                    ys.append(label)
                    xs.append(_jitter(w))
                    ys.append(label)
    return np.stack(xs, axis=0).astype(np.float32), np.array(ys, dtype=np.float32)


class MultiScaleTheftPoseNet(nn.Module):
    """v2: Parallel multi-scale temporal convs (k=3, k=5) + BiGRU + attention-like pooling."""

    def __init__(self, in_features: int = FEATURE_DIM, hidden_dim: int = 64, dropout: float = 0.30):
        super().__init__()
        half = hidden_dim // 2
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_features, half, kernel_size=3, padding=1),
            nn.BatchNorm1d(half),
            nn.SiLU(),
        )
        self.branch5 = nn.Sequential(
            nn.Conv1d(in_features, half, kernel_size=5, padding=2),
            nn.BatchNorm1d(half),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        h = torch.cat([self.branch3(xt), self.branch5(xt)], dim=1)
        h = self.fuse(h).transpose(1, 2)
        out, _ = self.gru(h)
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=-1)
        return self.head(pooled).squeeze(-1)


def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 2.0, smooth: float = 0.04) -> torch.Tensor:
    targets_s = targets * (1.0 - smooth) + 0.5 * smooth
    bce = F.binary_cross_entropy_with_logits(logits, targets_s, reduction="none")
    pt = torch.exp(-bce)
    return (((1.0 - pt) ** gamma) * bce).mean()


def main() -> None:
    set_seed(42)
    cfg = PipelineConfig()
    splits = json.loads((DATA_DIR / "splits.json").read_text(encoding="utf-8"))

    X_tr, y_tr = build_windows(splits["train"], window_size=cfg.window_size, stride=cfg.window_stride, augment=True)
    X_va, y_va = build_windows(splits["val"], window_size=cfg.window_size, stride=cfg.window_stride, augment=False)
    print(f"[train_v2] Windows: train={len(X_tr)} (pos={int(y_tr.sum())}), val={len(X_va)} (pos={int(y_va.sum())})", flush=True)

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=64, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)), batch_size=64)

    model = MultiScaleTheftPoseNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-4)
    epochs = 40
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_auc = -1.0
    pt_path = MODELS_DIR / "theft_posenet_v2.pt"
    onnx_path = MODELS_DIR / "theft_posenet_v2.onnx"

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by in tr_loader:
            optimizer.zero_grad()
            loss = focal_bce_loss(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * len(bx)
        scheduler.step()

        model.eval()
        va_probs, va_true = [], []
        with torch.no_grad():
            for bx, by in va_loader:
                va_probs.extend(torch.sigmoid(model(bx)).numpy().tolist())
                va_true.extend(by.numpy().tolist())
        auc = roc_auc_score(va_true, va_probs) if len(set(va_true)) > 1 else 0.0
        f1 = f1_score(va_true, [1 if p >= 0.5 else 0 for p in va_probs], zero_division=0)
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), pt_path)
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:02d}/{epochs} | loss={tr_loss/len(X_tr):.4f} | val_auc={auc:.4f} | val_f1={f1:.4f}", flush=True)

    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    model.eval()
    dummy = torch.randn(1, cfg.window_size, FEATURE_DIM, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["pose_window"],
        output_names=["logit"],
        dynamic_axes={"pose_window": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"[train_v2] Best val AUC={best_auc:.4f}. Exported -> {onnx_path} ({onnx_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
