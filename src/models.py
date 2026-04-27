"""Binary classifier: frozen pretrained ResNet-18 + 2-class linear head.

Intentionally simple — the classifier just needs to exhibit systematic errors
due to spurious correlations in the training data.  It is *not* the object of
evaluation; the benchmark metrics are.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class BinaryClassifier(nn.Module):
    """Pretrained ResNet-18 backbone + 2-class linear head.

    The penultimate-layer features are exposed via ``forward_features`` so
    discovery algorithms can cluster on them without hooking.
    """

    def __init__(self, pretrained: bool = True, freeze_backbone: bool = True) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        self.feat_dim = backbone.fc.in_features  # 512
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Linear(self.feat_dim, 2)
        self.frozen = freeze_backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.frozen:
            with torch.no_grad():
                return self.backbone(x)
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def build_model(cfg_model: dict) -> BinaryClassifier:
    return BinaryClassifier(
        pretrained=cfg_model.get("pretrained", True),
        freeze_backbone=cfg_model.get("freeze_backbone", True),
    )
