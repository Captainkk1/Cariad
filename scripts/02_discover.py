"""Run an error mode discovery algorithm on a previously-saved predictions table.

Usage:
    python scripts/02_discover.py --method loss_cluster
    python scripts/02_discover.py --method feature_gmm --override discovery.num_slices=15
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.discovery import build  # noqa: E402
from src.inference import load_features  # noqa: E402
from src.utils import dump_json, get_run_dir, load_config, setup_logging  # noqa: E402

log = logging.getLogger("discover")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/colab.yaml")
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        help="overrides discovery.method from config",
    )
    parser.add_argument("--split", type=str, default="val")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config, args.override)
    if args.method:
        cfg["discovery"]["method"] = args.method

    method = cfg["discovery"]["method"]
    pred_path = get_run_dir(cfg) / f"predictions_{args.split}.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"Run scripts/01_train.py first — missing {pred_path}")

    meta, feats = load_features(pred_path)
    algo = build(method, cfg["discovery"])
    log.info("Running discovery method=%s on %d samples (D=%d)", method, len(meta), feats.shape[1])
    slices = algo(meta, feats)

    out_path = get_run_dir(cfg) / f"predicted_slices_{method}_{args.split}.json"
    dump_json([s.to_dict() for s in slices], out_path)
    log.info("Wrote %d predicted slices → %s", len(slices), out_path)


if __name__ == "__main__":
    main()
