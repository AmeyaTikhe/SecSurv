"""Train Upgrade v4: Hard-Negative Mined + Temperature-Calibrated MultiScaleTheftPoseNet."""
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
from sklearn.metrics import f1_score, precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATA_DIR, MODELS_DIR, PipelineConfig  # noqa: E402
from scripts.train_v2 import MultiScaleTheftPoseNet, build_windows  # noqa: E402
from src.pose_tracker import FEATURE_DIM  # noqa: E402
from src.theft_model import TheftScorerONNX  # noqa: E402


def set_seed(seed: int = 123) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def weighted_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    gamma: float = 2.0,
    smooth: float = 0.03,
) -> torch.Tensor:
    targets_s = targets * (1.0 - smooth) + 0.5 * smooth
    bce = F.binary_cross_entropy_with_logits(logits, targets_s, reduction="none")
    pt = torch.exp(-bce)
    return (weights * ((1.0 - pt) ** gamma) * bce).mean()


def main() -> None:
    set_seed(123)
    cfg = PipelineConfig()
    splits = json.loads((DATA_DIR / "splits.json").read_text(encoding="utf-8"))

    X_tr, y_tr = build_windows(splits["train"], window_size=cfg.window_size, stride=cfg.window_stride, augment=True)
    X_va, y_va = build_windows(splits["val"], window_size=cfg.window_size, stride=cfg.window_stride, augment=False)

    # Pass 1: Mine hard negatives using v2 ONNX model (normal windows with false-positive tendency)
    v2_onnx = MODELS_DIR / "theft_posenet_v2.onnx"
    weights = np.ones(len(y_tr), dtype=np.float32)
    if v2_onnx.exists():
        scorer = TheftScorerONNX(v2_onnx, window_size=cfg.window_size)
        hard_neg = 0
        for i in range(len(X_tr)):
            if y_tr[i] == 0:
                sc = scorer.score_window(X_tr[i])
                if sc >= 0.35:
                    weights[i] = 3.5  # Strongly penalize false-alarm-prone normal poses
                    hard_neg += 1
                else:
                    weights[i] = 1.25  # Mild precision bias to keep false alarms low
        print(f"[train_v4] Hard-negative mining: upweighted {hard_neg}/{int((y_tr == 0).sum())} normal windows", flush=True)

    tr_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr), torch.from_numpy(weights))
    va_ds = TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va))
    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=64)

    model = MultiScaleTheftPoseNet(in_features=FEATURE_DIM, hidden_dim=64, dropout=0.35)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
    epochs = 35
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = -1.0
    pt_path = MODELS_DIR / "theft_posenet_v4.pt"
    onnx_path = MODELS_DIR / "theft_posenet_v4.onnx"

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by, bw in tr_loader:
            optimizer.zero_grad()
            loss = weighted_focal_loss(model(bx), by, bw)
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
        preds = [1 if p >= 0.72 else 0 for p in va_probs]
        f1 = f1_score(va_true, preds, zero_division=0)
        prec = precision_score(va_true, preds, zero_division=0)
        # Optimize for combined AUC + Precision (fewer false positives = fewer wasted VLM tokens)
        combo = 0.6 * auc + 0.4 * prec
        if combo > best_score:
            best_score = combo
            torch.save(model.state_dict(), pt_path)
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"  Epoch {epoch:02d}/{epochs} | loss={tr_loss/len(X_tr):.4f} | "
                f"val_auc={auc:.4f} | val_prec@0.72={prec:.4f} | val_f1={f1:.4f}",
                flush=True,
            )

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
    print(f"[train_v4] Exported -> {onnx_path} ({onnx_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
