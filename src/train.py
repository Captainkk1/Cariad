"""Training loop for the binary classifier."""
from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import build_dataloaders
from .models import build_model
from .utils import auto_device, get_run_dir, seed_everything

log = logging.getLogger(__name__)


def train(cfg: dict) -> Path:
    """Train a classifier and return the path to the saved checkpoint."""
    seed_everything(cfg["train"]["seed"])
    device = auto_device(cfg["train"]["device"])

    loaders = build_dataloaders(cfg["data"], augment_train=True)
    model = build_model(cfg["model"]).to(device)
    optim = _build_optimizer(model, cfg["train"])
    criterion = nn.CrossEntropyLoss()

    best_val_acc, best_state = 0.0, None
    for epoch in range(cfg["train"]["epochs"]):
        _train_one_epoch(model, loaders["train"], optim, criterion, device, epoch, cfg)
        val_acc = _evaluate(model, loaders["val"], device)
        log.info("Epoch %d | val_acc=%.4f", epoch, val_acc)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        best_state = model.state_dict()

    out_dir = get_run_dir(cfg)
    ckpt_path = out_dir / "model.pt"
    torch.save(
        {"state_dict": best_state, "config": cfg, "best_val_acc": best_val_acc},
        ckpt_path,
    )
    log.info("Saved checkpoint → %s (best_val_acc=%.4f)", ckpt_path, best_val_acc)
    return ckpt_path


def _build_optimizer(model: nn.Module, cfg_train: dict) -> torch.optim.Optimizer:
    name = cfg_train["optimizer"].lower()
    # Only optimise the head when the backbone is frozen.
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "sgd":
        return torch.optim.SGD(
            params,
            lr=cfg_train["lr"],
            momentum=cfg_train["momentum"],
            weight_decay=cfg_train["weight_decay"],
        )
    if name == "adam":
        return torch.optim.Adam(
            params, lr=cfg_train["lr"], weight_decay=cfg_train["weight_decay"]
        )
    raise ValueError(f"Unknown optimizer: {name}")


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optim: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    cfg: dict,
) -> None:
    model.train()
    pbar = tqdm(loader, desc=f"train ep{epoch}", leave=False)
    running = 0.0
    for step, (x, y, _idx) in enumerate(pbar):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optim.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optim.step()
        running += loss.item()
        if step % cfg["train"]["log_interval"] == 0:
            pbar.set_postfix(loss=f"{running / (step + 1):.4f}")


@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)
