"""Evaluate predicted partitions against reference partitions.

Usage:
    python scripts/03_evaluate.py --method loss_cluster
    python scripts/03_evaluate.py --method random --split val
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import get_split  # noqa: E402
from src.discovery.base import PredictedSlice  # noqa: E402
from src.evaluation import build_reference_partitions, evaluate_all  # noqa: E402
from src.utils import dump_json, get_run_dir, load_config, setup_logging  # noqa: E402

log = logging.getLogger("evaluate")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/colab.yaml")
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument("--method", type=str, default=None)
    parser.add_argument("--split", type=str, default="val")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config, args.override)
    if args.method:
        cfg["discovery"]["method"] = args.method
    method = cfg["discovery"]["method"]

    run_dir = get_run_dir(cfg)
    pred_path = run_dir / f"predictions_{args.split}.parquet"
    slice_path = run_dir / f"predicted_slices_{method}_{args.split}.json"

    if not pred_path.exists() or not slice_path.exists():
        raise FileNotFoundError(
            f"Need both {pred_path.name} and {slice_path.name} — "
            "run scripts/01_train.py and scripts/02_discover.py first."
        )

    predictions = pd.read_parquet(pred_path)
    with open(slice_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    predicted = [
        PredictedSlice(
            sample_indices=np.asarray(d["sample_indices"], dtype=int),
            score=float(d["score"]),
            metadata=d.get("metadata", {}),
        )
        for d in raw
    ]

    sp = get_split(cfg["data"], args.split)
    n_total = len(sp.attributes)
    all_attributes = sp.attributes.reset_index(drop=True)

    ref_parts = build_reference_partitions(cfg, predictions, split=args.split)
    log.info("Built %d reference partitions", len(ref_parts))

    metrics = evaluate_all(
        predicted, ref_parts, predictions,
        all_attributes=all_attributes,
        n_total=n_total,
    )
    metrics["method"] = method
    metrics["split"] = args.split
    metrics["target_attribute"] = cfg["data"]["target_attribute"]
    metrics["reference_partitions"] = [r.to_dict() for r in ref_parts]

    out_json = run_dir / f"metrics_{method}_{args.split}.json"
    dump_json(metrics, out_json)
    log.info("Saved metrics -> %s", out_json)

    out_md = run_dir / f"report_{method}_{args.split}.md"
    out_md.write_text(_render_report(metrics), encoding="utf-8")
    log.info("Saved report  -> %s", out_md)


def _render_report(m: dict) -> str:
    lines = [
        f"# Error Mode Discovery Report -- {m['method']} ({m['split']})",
        "",
        f"* Target attribute: **{m['target_attribute']}**",
        f"* Overall classifier error rate: **{m['overall_error_rate']:.4f}**",
        f"* Reference partitions: {m['n_reference']}, Predicted: {m['n_predicted']}",
        "",
        "## Headline metrics (5-metric bundle)",
        "",
        "| Metric | Value |",
        "|:---|---:|",
        f"| Precision (mean) | {m['precision']:.3f} |",
        f"| Best Error Recall | {m['best_error_recall']:.3f} |",
        f"| Mean Error Concentration | {m['mean_error_concentration']:.2f}x |",
        f"| Discovery Rate (IoU>=0.25) | {m['discovery_rate_iou25']:.3f} |",
        f"| Discovery Rate (IoU>=0.50) | {m['discovery_rate_iou50']:.3f} |",
        f"| Mean Purity Lift | {m['mean_purity_lift']:.3f} |",
        "",
        "## Predicted partitions (by algorithm score)",
        "| rank | size | score | prec | recall | err_conc | pur_lift | best ref | IoU |",
        "|---:|---:|---:|---:|---:|---:|---:|:---|---:|",
    ]
    for d in m["per_predicted_partition"]:
        lines.append(
            f"| {d['rank']} | {d['size']} | {d['score']:.3f} | "
            f"{d['precision']:.3f} | {d['error_recall']:.3f} | "
            f"{d['error_concentration']:.2f}x | "
            f"{d['purity_lift']:.3f} | {d.get('best_matching_ref') or '--'} | "
            f"{d['best_ref_iou']:.3f} |"
        )
    lines += [
        "",
        "## Reference partitions (worst-error first)",
        "| attribute | val | size | err_rate | best IoU | matched pred |",
        "|:---|---:|---:|---:|---:|---:|",
    ]
    for g in m["per_reference_partition"]:
        lines.append(
            f"| {g['attribute']} | {g['value']} | {g['size']} | "
            f"{g['error_rate']:.3f} | {g['best_iou']:.3f} | {g['best_pred_rank']} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
