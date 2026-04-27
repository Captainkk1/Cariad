"""Run a trained classifier over a split and dump per-sample predictions, losses, features.

The output table is the input that every error mode discovery algorithm expects:

    columns:
        sample_idx           int   row index in CelebASplit.attributes
        filename             str   source image filename
        label                int   ground-truth target label (0/1)
        pred                 int   argmax prediction
        prob_0, prob_1       float per-class softmax probabilities
        loss                 float per-sample cross-entropy loss
        is_error             bool  pred != label
        f0, f1, ..., fD-1    float penultimate-layer features (D depends on backbone)
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from torch.utils.data import Subset

from .data import build_dataloaders
from .models import build_model
from .utils import auto_device, get_run_dir

log = logging.getLogger(__name__)


def run_inference(cfg: dict, split: str = "val") -> Path:
    """Load checkpoint and produce predictions on the requested split."""
    device = auto_device(cfg["train"]["device"])
    ckpt_path = get_run_dir(cfg) / "model.pt"
    ckpt = torch.load(ckpt_path, map_location=device)

    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    loaders = build_dataloaders(cfg["data"], augment_train=False)
    loader = loaders[split]
    df = _predict(model, loader, device)
    ds = loader.dataset
    if isinstance(ds, Subset):
        ds = ds.dataset  # unwrap Subset → CelebADataset
    df["filename"] = [ds.split.filenames[i] for i in df["sample_idx"]]

    out = get_run_dir(cfg) / f"predictions_{split}.parquet"
    df.to_parquet(out, index=False)
    log.info("Wrote predictions → %s  (n=%d, errors=%d)", out, len(df), int(df["is_error"].sum()))
    return out


@torch.no_grad()
def _predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> pd.DataFrame:
    indices, labels, preds, losses, probs, features = [], [], [], [], [], []
    for x, y, idx in tqdm(loader, desc="inference", leave=False):
        x = x.to(device, non_blocking=True)
        y_dev = y.to(device, non_blocking=True)

        feats = model.forward_features(x)
        logits = model.head(feats)
        loss = F.cross_entropy(logits, y_dev, reduction="none")
        prob = F.softmax(logits, dim=1)
        pred = prob.argmax(dim=1)

        indices.append(idx.numpy())
        labels.append(y.numpy())
        preds.append(pred.cpu().numpy())
        losses.append(loss.cpu().numpy())
        probs.append(prob.cpu().numpy())
        features.append(feats.cpu().numpy())

    sample_idx = np.concatenate(indices)
    label = np.concatenate(labels)
    pred = np.concatenate(preds)
    loss = np.concatenate(losses)
    prob = np.concatenate(probs, axis=0)
    feat = np.concatenate(features, axis=0)

    df = pd.DataFrame(
        {
            "sample_idx": sample_idx,
            "label": label,
            "pred": pred,
            "loss": loss,
            "prob_0": prob[:, 0],
            "prob_1": prob[:, 1],
            "is_error": pred != label,
        }
    )
    feat_cols = pd.DataFrame(feat, columns=[f"f{i}" for i in range(feat.shape[1])])
    return pd.concat([df, feat_cols], axis=1)


def load_features(predictions_path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Helper: split a predictions parquet into (meta-only df, feature matrix)."""
    df = pd.read_parquet(predictions_path)
    feat_cols = [c for c in df.columns if c.startswith("f") and c[1:].isdigit()]
    feats = df[feat_cols].to_numpy(dtype=np.float32)
    meta = df.drop(columns=feat_cols)
    return meta, feats
