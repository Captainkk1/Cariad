"""CelebA dataset wrapper.

We deliberately load *all 40 attributes* (so evaluation can use the
held-out 39 as ground-truth slice annotations) but the training script
only consumes ``target_attribute`` as the supervised label.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Standard CelebA partition codes used in list_eval_partition.txt
SPLIT_CODE = {"train": 0, "val": 1, "test": 2}


@dataclass
class CelebASplit:
    """Lightweight container so callers can build their own DataLoaders."""

    root: Path
    split: str
    target_attribute: str
    image_size: int = 224

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self._load_metadata()

    # ------------------------------------------------------------------ #
    # metadata
    # ------------------------------------------------------------------ #
    def _load_metadata(self) -> None:
        # Accept both the flat layout (everything under <root>/) and the
        # official CelebA distribution layout (<root>/Anno, <root>/Eval, <root>/Img).
        attr_path = _resolve(self.root, "list_attr_celeba.txt", subdir="Anno")
        part_path = _resolve(self.root, "list_eval_partition.txt", subdir="Eval")
        img_dir = _resolve_dir(self.root, "img_align_celeba", subdir="Img")

        for p in (attr_path, part_path, img_dir):
            if p is None or not p.exists():
                raise FileNotFoundError(
                    f"Missing CelebA file/dir under {self.root}. See README for layout."
                )

        # list_attr_celeba.txt: line 1 = N, line 2 = attribute names, rest = data
        attrs = pd.read_csv(
            attr_path, sep=r"\s+", skiprows=1, header=0, index_col=0
        )
        attrs = attrs.replace(-1, 0).astype("int8")  # {-1, 1} -> {0, 1}
        self.attributes = attrs

        partitions = pd.read_csv(
            part_path, sep=r"\s+", header=None, names=["filename", "split"], index_col=0
        )

        if self.target_attribute not in attrs.columns:
            raise ValueError(
                f"target_attribute={self.target_attribute!r} not in CelebA attributes. "
                f"Available: {list(attrs.columns)}"
            )

        # Filter to requested split
        mask = partitions["split"] == SPLIT_CODE[self.split]
        self.filenames = partitions.index[mask].tolist()
        self.attributes = self.attributes.loc[self.filenames]
        self.image_dir = img_dir


def _resolve(root: Path, name: str, subdir: str | None = None) -> Path | None:
    """Return whichever path actually exists: <root>/<name> or <root>/<subdir>/<name>."""
    candidates = [root / name]
    if subdir is not None:
        candidates.append(root / subdir / name)
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]  # the caller will raise a clear FileNotFoundError


def _resolve_dir(root: Path, name: str, subdir: str | None = None) -> Path | None:
    """Like _resolve but for the image directory; auto-extracts the .zip on first call."""
    direct = _resolve(root, name, subdir=subdir)
    if direct is not None and direct.exists():
        return direct
    # Look for an unextracted zip and extract it lazily — handy on Colab.
    zip_candidates = [
        root / "img_align_celeba.zip",
        root / "Img" / "img_align_celeba.zip",
    ]
    for zp in zip_candidates:
        if zp.exists():
            import zipfile
            target = zp.parent
            with zipfile.ZipFile(zp) as z:
                z.extractall(target)
            extracted = target / name
            if extracted.exists():
                return extracted
    return direct


class CelebADataset(Dataset):
    """Returns ``(image, target_label, sample_index)`` tuples.

    The third element makes it trivial to align predictions/features with
    the row index of ``CelebASplit.attributes`` after inference.
    """

    def __init__(self, split: CelebASplit, augment: bool = False) -> None:
        self.split = split
        self.target = split.target_attribute
        self.transform = _build_transform(split.image_size, augment=augment)

    def __len__(self) -> int:
        return len(self.split.filenames)

    def __getitem__(self, idx: int):
        filename = self.split.filenames[idx]
        path = self.split.image_dir / filename
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        label = int(self.split.attributes.iloc[idx][self.target])
        return img, label, idx


def _build_transform(image_size: int, augment: bool) -> transforms.Compose:
    # Standard ImageNet normalisation since we use a pretrained backbone.
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    if augment:
        return transforms.Compose(
            [
                transforms.Resize(image_size + 32),
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def build_dataloaders(
    cfg_data: dict, augment_train: bool = True
) -> dict[str, DataLoader]:
    """Build train/val/test loaders from the ``data`` config block.

    Supports two memory/time knobs:
        * ``train_subset_size``: int  — randomly subsample the training set
        * ``val_subset_size``:   int  — same for val (useful for fast iteration)
    """
    import numpy as np
    from torch.utils.data import Subset

    rng = np.random.default_rng(0)
    subset_keys = {"train": "train_subset_size", "val": "val_subset_size"}

    loaders: dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        s = CelebASplit(
            root=cfg_data["root"],
            split=split,
            target_attribute=cfg_data["target_attribute"],
            image_size=cfg_data["image_size"],
        )
        ds: Dataset = CelebADataset(s, augment=(augment_train and split == "train"))

        n_max = cfg_data.get(subset_keys.get(split, ""), None)
        if n_max and n_max > 0 and n_max < len(ds):
            indices = rng.choice(len(ds), size=int(n_max), replace=False)
            ds = Subset(ds, sorted(indices.tolist()))

        loaders[split] = DataLoader(
            ds,
            batch_size=cfg_data["batch_size"],
            shuffle=(split == "train"),
            num_workers=cfg_data["num_workers"],
            pin_memory=True,
            drop_last=False,
        )
    return loaders


def get_split(cfg_data: dict, split: str) -> CelebASplit:
    """Convenience for evaluation — returns the metadata-only split object."""
    return CelebASplit(
        root=cfg_data["root"],
        split=split,
        target_attribute=cfg_data["target_attribute"],
        image_size=cfg_data["image_size"],
    )
