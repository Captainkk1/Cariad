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


def iter_splits_after_subsample(
    cfg_data: dict, augment_train: bool = True
) -> tuple[list[tuple[str, CelebASplit, Dataset]], Path]:
    """Apply the same RNG + subset rules as dataloaders: train/val/test order, seed 0.

    Returns ``(pairs, image_dir)``. Each ``pairs`` element is ``(split_name, split_meta, dataset)``
    where ``dataset`` may be a :class:`torch.utils.data.Subset`.

    ``image_dir`` is the CelebA ``img_align_celeba`` folder (same for all splits).
    """
    import numpy as np
    from torch.utils.data import Subset

    rng = np.random.default_rng(0)
    subset_keys = {"train": "train_subset_size", "val": "val_subset_size"}

    pairs: list[tuple[str, CelebASplit, Dataset]] = []
    image_dir: Optional[Path] = None

    for split in ("train", "val", "test"):
        s = CelebASplit(
            root=cfg_data["root"],
            split=split,
            target_attribute=cfg_data["target_attribute"],
            image_size=cfg_data["image_size"],
        )
        if image_dir is None:
            image_dir = s.image_dir
        elif s.image_dir != image_dir:
            raise AssertionError("Inconsistent image_dir across CelebA splits.")

        ds: Dataset = CelebADataset(s, augment=(augment_train and split == "train"))

        n_max = cfg_data.get(subset_keys.get(split, ""), None)
        if n_max and int(n_max) > 0 and int(n_max) < len(ds):
            indices = rng.choice(len(ds), size=int(n_max), replace=False)
            ds = Subset(ds, sorted(indices.tolist()))

        pairs.append((split, s, ds))

    assert image_dir is not None
    return pairs, image_dir


def kept_celeba_image_filenames(cfg_data: dict) -> tuple[set[str], Path]:
    """Basenames under ``img_align_celeba`` that loaders may open for this config."""
    pairs, image_dir = iter_splits_after_subsample(cfg_data, augment_train=False)
    keep: set[str] = set()
    from torch.utils.data import Subset

    for _, s, ds in pairs:
        if isinstance(ds, Subset):
            for i in ds.indices:
                keep.add(s.filenames[i])
        else:
            keep.update(s.filenames)
    return keep, image_dir


def build_dataloaders(
    cfg_data: dict, augment_train: bool = True
) -> dict[str, DataLoader]:
    """Build train/val/test loaders from the ``data`` config block.

    Supports two memory/time knobs:
        * ``train_subset_size``: int  — randomly subsample the training set
        * ``val_subset_size``:   int  — same for val (useful for fast iteration)
    """
    pairs, _image_dir = iter_splits_after_subsample(cfg_data, augment_train=augment_train)

    loaders: dict[str, DataLoader] = {}
    for split, _s, ds in pairs:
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


def verify_dataloaders_one_batch(cfg_data: dict) -> None:
    """Raise if train/val/test loaders cannot yield one mini-batch."""
    loaders = build_dataloaders(cfg_data, augment_train=True)
    for loader in loaders.values():
        imgs, labels, idx = next(iter(loader))
        assert imgs.ndim == 4
        assert len(labels) == len(idx)


def _load_data_config_dict(cfg_path: Path, cwd: Path, data_root_override: str | None) -> dict:
    import yaml

    with open(cfg_path, encoding="utf-8") as f:
        full = yaml.safe_load(f)

    cfg = dict(full["data"])
    raw = cfg.get("root", "./celeba_raw")
    if data_root_override:
        cfg["root"] = str(Path(data_root_override).expanduser().resolve())
    elif not Path(raw).is_absolute():
        cfg["root"] = str((cwd / raw).resolve())
    else:
        cfg["root"] = str(Path(raw))
    cfg.setdefault("image_size", 224)
    return cfg


def _cli_prune_celeba(argv: list[str] | None = None) -> int:
    """CLI: delete train-split images excluded by ``train_subset_size``. See Readme."""
    import argparse
    import sys

    repo = Path(__file__).resolve().parents[1]
    cwd = repo

    parser = argparse.ArgumentParser(
        prog="python -m src.data",
        description="Prune CelebA train images not used after train_subset_size (same RNG as loaders).",
    )
    parser.add_argument(
        "--prune-unused-train",
        action="store_true",
        help="Required flag to activate this CLI (otherwise import-only).",
    )
    parser.add_argument("--config", type=Path, default=cwd / "configs/server.yaml")
    parser.add_argument(
        "--data-root",
        default=None,
        help="Override data.root instead of YAML value (resolved against repo cwd).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show counts only; do not delete",
    )
    parser.add_argument("--yes", action="store_true", help="Confirm deletion")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only run one batch through each loader then exit",
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if not args.prune_unused_train:
        parser.error(
            "Pass --prune-unused-train to run pruning. Example: "
            "`python -m src.data --prune-unused-train --dry-run`"
        )

    cfg_path = args.config
    if not cfg_path.is_file():
        print(f"Config not found: {cfg_path}", flush=True)
        return 1

    cfg_data = _load_data_config_dict(cfg_path.resolve(), cwd, args.data_root)

    if args.verify_only:
        verify_dataloaders_one_batch(cfg_data)
        print("verify-only: loaders OK (one batch each).", flush=True)
        return 0

    keep, img_dir = kept_celeba_image_filenames(cfg_data)
    s_train = CelebASplit(
        root=cfg_data["root"],
        split="train",
        target_attribute=cfg_data["target_attribute"],
        image_size=cfg_data["image_size"],
    )
    train_all = set(s_train.filenames)
    to_remove = sorted(train_all - keep)

    print(f"CelebA root (resolved): {cfg_data['root']}", flush=True)
    print(f"Image dir: {img_dir}", flush=True)
    print(f"Train partition size: {len(train_all)}", flush=True)
    print(f"Must keep (subsampling-aware): {len(keep)}", flush=True)
    print(f"Train images safe to delete: {len(to_remove)}", flush=True)

    if args.dry_run:
        print("Dry-run: no files deleted.", flush=True)
        for name in to_remove[:24]:
            print(f"  would delete {name}", flush=True)
        if len(to_remove) > 24:
            print(f"  … and {len(to_remove) - 24} more", flush=True)
        return 0

    if not args.yes:
        print(
            "Re-run with --yes to delete. Deletes only excluded train-split images.",
            flush=True,
        )
        return 2

    removed = 0
    missing = 0
    for name in to_remove:
        path = img_dir / name
        if path.exists() and path.is_file():
            path.unlink()
            removed += 1
        else:
            missing += 1

    print(f"Deleted {removed} files ({missing} already absent).", flush=True)
    verify_dataloaders_one_batch(cfg_data)
    print("Post-delete: loaders verified (one batch each).", flush=True)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_cli_prune_celeba())
