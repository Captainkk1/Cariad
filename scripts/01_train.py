"""Train a binary classifier on CelebA.

Usage:
    python scripts/01_train.py --config configs/colab.yaml
    python scripts/01_train.py --config configs/colab.yaml --override train.epochs=5

Then run inference on the validation split, which produces the input file
that all downstream discovery / evaluation scripts consume.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import run_inference  # noqa: E402
from src.train import train  # noqa: E402
from src.utils import load_config, setup_logging  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/colab.yaml")
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument("--skip-train", action="store_true", help="only run inference")
    parser.add_argument("--inference-split", type=str, default="val")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config, args.override)

    if not args.skip_train:
        train(cfg)
    run_inference(cfg, split=args.inference_split)


if __name__ == "__main__":
    main()
