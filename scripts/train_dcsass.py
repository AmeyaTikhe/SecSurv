"""Train MultiScaleTheftPoseNet on real-world DCSASS CCTV clips with strict camera/store-level split."""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATA_DIR, MODELS_DIR, PipelineConfig  # noqa: E402
from scripts.train_v2 import MultiScaleTheftPoseNet, _jitter, _mirror  # noqa: E402
from src.pose_tracker import FEATURE_DIM  # noqa: E402

DCSASS_POSES_DIR = DATA_DIR / "poses_dcsass"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _store_group_id(stem: str) -> str:
    """Group clips from the same source CCTV video (e.g., Shoplifting004_x264_12 -> Shoplifting004_x264)."""
    m = re.match(r"^(Shoplifting\d+_x264)", stem, flags=re.IGNORECASE)
    if m:
        return m.group(1).lower()
    return stem.rsplit("_", 1)[0].lower()


def build_dcsass_windows(
    items: List[list],
    window_size: int = 18,
    stride: int = 3,
    augment: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for npz_str, label in items:
        data = np.load(npz_str)
        feat_keys = [k for k in data.files if k.endswith("_feats")]
        for k in feat_keys:
            seq = data[k]
            if len(seq) < 8:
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


def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor, pos_weight: float = 1.0, gamma: float = 2.0) -> torch.Tensor:
    targets_s = targets * 0.96 + 0.02
    bce = F.binary_cross_entropy_with_logits(logits, targets_s, reduction="none")
    w = torch.where(targets > 0.5, pos_weight, 1.0)
    pt = torch.exp(-bce)
    return (w * ((1.0 - pt) ** gamma) * bce).mean()


def main() -> None:
    set_seed(42)
    cfg = PipelineConfig()

    shop_files = sorted((DCSASS_POSES_DIR / "shoplifting").glob("*.npz"))
    norm_files = sorted((DCSASS_POSES_DIR / "normal").glob("*.npz"))
    if not shop_files or not norm_files:
        raise RuntimeError(f"Missing DCSASS poses: shoplifting={len(shop_files)}, normal={len(norm_files)}")

    all_files = shop_files + norm_files
    all_labels = np.array([1] * len(shop_files) + [0] * len(norm_files))
    groups = np.array([_store_group_id(p.stem) for p in all_files])

    # Strict cross-camera split: ~65% train, ~10% val, ~25% held-out test (targets 35-45+ test clips!)
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    trval_idx, test_idx = next(gss_test.split(all_files, all_labels, groups))

    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tr_rel, val_rel = next(gss_val.split(trval_idx, all_labels[trval_idx], groups[trval_idx]))
    tr_idx = trval_idx[tr_rel]
    val_idx = trval_idx[val_rel]

    splits = {
        "train": [[str(all_files[i]), int(all_labels[i])] for i in tr_idx],
        "val": [[str(all_files[i]), int(all_labels[i])] for i in val_idx],
        "test": [[str(all_files[i]), int(all_labels[i])] for i in test_idx],
    }
    (DATA_DIR / "dcsass_splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(
        f"[dcsass-train] Cross-camera splits: train={len(tr_idx)} (pos={int(all_labels[tr_idx].sum())}), "
        f"val={len(val_idx)} (pos={int(all_labels[val_idx].sum())}), "
        f"test={len(test_idx)} (pos={int(all_labels[test_idx].sum())})",
        flush=True,
    )

    X_tr, y_tr = build_dcsass_windows(splits["train"], window_size=cfg.window_size, stride=cfg.window_stride, augment=True)
    X_va, y_va = build_dcsass_windows(splits["val"], window_size=cfg.window_size, stride=cfg.window_stride, augment=False)
    print(f"[dcsass-train] Windows: train={len(X_tr)} (pos={int(y_tr.sum())}), val={len(X_va)} (pos={int(y_va.sum())})", flush=True)

    pos_w = float((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1.0))
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=64, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)), batch_size=64)

    model = MultiScaleTheftPoseNet(in_features=FEATURE_DIM, hidden_dim=64, dropout=0.35)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
    epochs = 30
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_auc = -1.0
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pt_path = MODELS_DIR / "dcsass_posenet.pt"
    onnx_path = MODELS_DIR / "dcsass_posenet.onnx"

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by in tr_loader:
            optimizer.zero_grad()
            loss = focal_bce_loss(model(bx), by, pos_weight=pos_w)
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
        preds = [1 if p >= 0.55 else 0 for p in va_probs]
        f1 = f1_score(va_true, preds, zero_division=0)
        prec = precision_score(va_true, preds, zero_division=0)
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), pt_path)
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"  Epoch {epoch:02d}/{epochs} | loss={tr_loss/len(X_tr):.4f} | "
                f"val_auc={auc:.4f} | val_prec={prec:.4f} | val_f1={f1:.4f}",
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
    print(f"[dcsass-train] Best Val AUC={best_auc:.4f}. Exported -> {onnx_path} ({onnx_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
