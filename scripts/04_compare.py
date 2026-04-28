"""Run discovery algorithms and produce a unified comparison table.

Usage (assumes step 01_train.py has already run):
    python scripts/04_compare.py --config configs/colab.yaml
        # default: all four methods (random, loss_only, loss_cluster, feature_gmm)
    python scripts/04_compare.py --config configs/colab.yaml --core-only
        # skip feature_gmm for a faster run (three methods only)
    python scripts/04_compare.py --config configs/colab.yaml --methods random loss_only

Outputs:
    outputs/<run>/comparison_<split>.md   — markdown table for the presentation
    outputs/<run>/comparison_<split>.json — raw numbers
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import get_split  # noqa: E402
from src.discovery import ALL_METHODS, CORE_METHODS, build  # noqa: E402
from src.evaluation import build_reference_partitions, evaluate_all, normalize_recall_ks  # noqa: E402
from src.inference import load_features  # noqa: E402
from src.utils import dump_json, get_run_dir, load_config, setup_logging  # noqa: E402

log = logging.getLogger("compare")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/colab.yaml")
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument(
        "--methods", nargs="*", default=None,
        help="explicit list of algorithms (overrides default)",
    )
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="compare only random, loss_only, loss_cluster (skip feature_gmm; faster)",
    )
    parser.add_argument("--split", type=str, default="val")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config, args.override)
    recall_ks = _recall_ks(cfg)
    recall_cols = [f"Recall@{k}" for k in recall_ks]

    if args.methods:
        methods = args.methods
    elif args.core_only:
        methods = CORE_METHODS
    else:
        methods = ALL_METHODS

    run_dir = get_run_dir(cfg)
    pred_path = run_dir / f"predictions_{args.split}.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"Run scripts/01_train.py first — missing {pred_path}")

    meta, feats = load_features(pred_path)
    sp = get_split(cfg["data"], args.split)
    n_total = len(sp.attributes)
    all_attributes = sp.attributes.reset_index(drop=True)
    ref_parts = build_reference_partitions(cfg, meta, split=args.split)
    log.info("Loaded %d samples, %d reference partitions", len(meta), len(ref_parts))

    rows = []
    all_results = {}
    for method in methods:
        log.info("--- Running %s ---", method)
        algo = build(method, cfg["discovery"])
        slices = algo(meta, feats)

        slice_path = run_dir / f"predicted_slices_{method}_{args.split}.json"
        dump_json([s.to_dict() for s in slices], slice_path)

        metrics = evaluate_all(
            slices, ref_parts, meta,
            all_attributes=all_attributes,
            n_total=n_total,
            recall_topk_slices=recall_ks,
            exclude_attributes=_excluded_attributes(cfg),
            top_attribute_summaries=int(cfg["evaluation"].get("interpretability_top_attributes", 3)),
        )
        all_results[method] = metrics
        rows.append(
            {
                "Method": method,
                "Mean Prec": metrics["precision"],
                "Union Prec": metrics["union_precision"],
                "Best Slice Recall": metrics["best_slice_error_recall"],
                "Err Conc": metrics["mean_error_concentration"],
                "DR @.25": metrics["discovery_rate_iou25"],
                "DR @.50": metrics["discovery_rate_iou50"],
                "Attr Lift": metrics["mean_attribute_lift"],
                "# Parts": metrics["n_predicted"],
            }
        )
        for recall_col in recall_cols:
            k = recall_col.split("@", 1)[1]
            rows[-1][recall_col] = metrics.get("recall_at_k", {}).get(k, 0.0)

    df = pd.DataFrame(rows)
    ordered_cols = ["Method", "Mean Prec", "Union Prec", *recall_cols, "Best Slice Recall", "Err Conc", "DR @.25", "DR @.50", "Attr Lift", "# Parts"]
    df = df[ordered_cols]
    print("\n" + df.to_markdown(index=False, floatfmt=".3f"))

    curve_path = run_dir / f"cumulative_recall_{args.split}.png"
    _plot_cumulative_recall(curve_path, all_results)
    log.info("Saved cumulative recall plot -> %s", curve_path)

    out_md = run_dir / f"comparison_{args.split}.md"
    report = _build_markdown(df, cfg, ref_parts, curve_path.name)
    out_md.write_text(report, encoding="utf-8")
    log.info("Saved comparison table -> %s", out_md)

    out_json = run_dir / f"comparison_{args.split}.json"
    dump_json({"methods": rows, "details": {k: v for k, v in all_results.items()}}, out_json)
    log.info("Saved raw results -> %s", out_json)


def _build_markdown(df: pd.DataFrame, cfg: dict, ref_parts, curve_name: str) -> str:
    lines = [
        "# Algorithm Comparison",
        "",
        f"Target: **{cfg['data']['target_attribute']}** | "
        f"Reference partitions: **{len(ref_parts)}** | "
        "Reference definition: **full attribute-defined subgroup**",
        "",
        "## Main table",
        "",
        df.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Metric interpretation",
        "",
        "| Metric | Measures | Tends to favor | Limitation |",
        "|:---|:---|:---|:---|",
        "| Mean Prec | Are individual slices error-dense? | small high-purity slices | weak on coverage |",
        "| Union Prec | Is the combined review pool error-dense? | concentrated review pools | can hide per-slice heterogeneity |",
        "| Recall@K | How many errors are found under a fixed review budget? | early-triage utility | depends on ranking and K choice |",
        "| Best Slice Recall | How much can the single strongest slice cover? | one big bucket of hard examples | not sufficient for mode discovery |",
        "| Err Conc | How much more error-dense is a slice than the population? | sharp failure pockets | can over-reward tiny slices |",
        "| DR @.25 / @.50 | Do predicted slices recover attribute-defined reference groups? | subgroup overlap | depends on oracle subgroup granularity |",
        "| Attr Lift | Are slices semantically coherent? | interpretable slices | does not prove high error density |",
        "| Full union recall | What if every slice is merged? | broad sample coverage | **diagnostic only**; often saturates |",
        "",
        "## Cumulative recall-by-rank",
        "",
        f"![Cumulative recall by rank]({curve_name})",
        "",
        "Full-union recall is intentionally excluded from the main table because it is treated as `diagnostic only`.",
        "",
        "---",
        "*Generated by `scripts/04_compare.py`*",
    ]
    return "\n".join(lines) + "\n"


def _excluded_attributes(cfg: dict) -> list[str]:
    excluded: list[str] = []
    if cfg["evaluation"].get("exclude_target_from_attribute_lift", True):
        excluded.append(cfg["data"]["target_attribute"])
    return excluded


def _recall_ks(cfg: dict) -> list[int]:
    return normalize_recall_ks(
        cfg["evaluation"].get("recall_k_values")
        or cfg["evaluation"].get("recall_topk_slices", 3)
    )


def _plot_cumulative_recall(path: Path, all_results: dict[str, dict]) -> None:
    plt.figure(figsize=(7, 4.5))
    for method, metrics in all_results.items():
        ranks = [point["rank"] for point in metrics.get("cumulative_union_error_recall_curve", [])]
        recalls = [point["recall"] for point in metrics.get("cumulative_union_error_recall_curve", [])]
        if not ranks:
            continue
        plt.plot(ranks, recalls, marker="o", linewidth=2, label=method)
    plt.xlabel("Top-N slices reviewed")
    plt.ylabel("Cumulative error recall")
    plt.ylim(0.0, 1.05)
    plt.grid(alpha=0.3)
    plt.title("Cumulative recall by rank")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
