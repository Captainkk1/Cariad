"""Run a minimal robustness sweep for benchmark conclusions.

The goal is not algorithm tuning. We only check whether the benchmark-level
story changes under a few nearby, reasonable hyperparameters.

Usage:
    python scripts/06_robustness_check.py --config configs/server.yaml
    python scripts/06_robustness_check.py --config configs/server.yaml --split test
"""
from __future__ import annotations

import argparse
import copy
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import get_split  # noqa: E402
from src.discovery import build  # noqa: E402
from src.evaluation import evaluate_all, normalize_recall_ks, build_reference_partitions  # noqa: E402
from src.inference import load_features  # noqa: E402
from src.utils import dump_json, get_run_dir, load_config, setup_logging  # noqa: E402

log = logging.getLogger("robustness")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/server.yaml")
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument("--split", type=str, default="val")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config, args.override)
    run_dir = get_run_dir(cfg)
    pred_path = run_dir / f"predictions_{args.split}.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"Run scripts/01_train.py first - missing {pred_path}")

    meta, feats = load_features(pred_path)
    sp = get_split(cfg["data"], args.split)
    n_total = len(sp.attributes)
    all_attributes = sp.attributes.reset_index(drop=True)
    ref_parts = build_reference_partitions(cfg, meta, split=args.split)
    recall_ks = normalize_recall_ks(
        cfg.get("evaluation", {}).get("recall_k_values")
        or cfg.get("evaluation", {}).get("recall_topk_slices", 3)
    )
    recall_cols = [f"Recall@{k}" for k in recall_ks]

    rows = []
    for case in _build_cases(cfg):
        log.info("--- Running %s / %s ---", case["group"], case["label"])
        discovery_cfg = copy.deepcopy(cfg["discovery"])
        for key, value in case["updates"]:
            _set_nested(discovery_cfg, key.split("."), value)

        algo = build(case["method"], discovery_cfg)
        slices = algo(meta, feats)
        metrics = evaluate_all(
            slices,
            ref_parts,
            meta,
            all_attributes=all_attributes,
            n_total=n_total,
            recall_topk_slices=recall_ks,
            exclude_attributes=_excluded_attributes(cfg),
            top_attribute_summaries=int(cfg["evaluation"].get("interpretability_top_attributes", 3)),
        )

        row = {
            "Setting Group": case["group"],
            "Method": case["method"],
            "Label": case["label"],
            "Overrides": ", ".join(f"{key}={value}" for key, value in case["updates"]),
            "Mean Prec": metrics["precision"],
            "Err Conc": metrics["mean_error_concentration"],
            "DR @.25": metrics["discovery_rate_iou25"],
            "Attr Lift": metrics["mean_attribute_lift"],
            "# Parts": metrics["n_predicted"],
            "Full Union Recall (diag)": metrics["full_union_error_recall"],
        }
        for recall_col in recall_cols:
            row[recall_col] = metrics["recall_at_k"].get(recall_col.split("@", 1)[1], 0.0)
        rows.append(row)

    df = pd.DataFrame(rows)
    ordered_cols = ["Setting Group", "Method", "Label", "Overrides", *recall_cols, "Mean Prec", "Err Conc", "DR @.25", "Attr Lift", "# Parts", "Full Union Recall (diag)"]
    df = df[ordered_cols]
    print("\n" + df.to_markdown(index=False, floatfmt=".3f"))

    out_json = run_dir / f"robustness_{args.split}.json"
    payload = {
        "rows": rows,
        "summary": {"bullets": _build_summary(df, recall_cols)},
    }
    dump_json(payload, out_json)
    log.info("Saved robustness json -> %s", out_json)

    out_md = run_dir / f"robustness_{args.split}.md"
    out_md.write_text(_render_markdown(df, recall_cols, payload["summary"]["bullets"]), encoding="utf-8")
    log.info("Saved robustness md -> %s", out_md)


def _build_cases(cfg: dict) -> list[dict]:
    robust = cfg.get("robustness", {})
    loss_fractions = [float(v) for v in robust.get("loss_fractions", [0.05, 0.10, 0.20])]
    num_slices_vals = [int(v) for v in robust.get("num_slices", [5, 10])]
    gmm_components = [int(v) for v in robust.get("gmm_components_per_class", [3, 5])]

    cases: list[dict] = []
    for frac in loss_fractions:
        cases.append(
            {
                "group": "loss_fraction",
                "method": "loss_only",
                "label": f"loss_only_top={frac:.2f}",
                "updates": [("loss_only.top_fraction", frac)],
            }
        )
        cases.append(
            {
                "group": "loss_fraction",
                "method": "loss_cluster",
                "label": f"loss_cluster_top={frac:.2f}",
                "updates": [("loss_cluster.top_loss_fraction", frac)],
            }
        )

    for num_slices in num_slices_vals:
        cases.append(
            {
                "group": "num_slices",
                "method": "loss_cluster",
                "label": f"loss_cluster_k={num_slices}",
                "updates": [("num_slices", num_slices)],
            }
        )
        cases.append(
            {
                "group": "num_slices",
                "method": "feature_gmm",
                "label": f"feature_gmm_k={num_slices}",
                "updates": [("num_slices", num_slices)],
            }
        )

    for n_components in gmm_components:
        cases.append(
            {
                "group": "gmm_components",
                "method": "feature_gmm",
                "label": f"feature_gmm_comp={n_components}",
                "updates": [("feature_gmm.n_components_per_class", n_components)],
            }
        )
    return cases


def _set_nested(d: dict, keys: list[str], value) -> None:
    cur = d
    for key in keys[:-1]:
        cur = cur.setdefault(key, {})
    cur[keys[-1]] = value


def _build_summary(df: pd.DataFrame, recall_cols: list[str]) -> list[str]:
    bullets: list[str] = []
    headline = "Recall@3" if "Recall@3" in recall_cols else recall_cols[min(1, len(recall_cols) - 1)]
    for group, sub_df in df.groupby("Setting Group"):
        best_recall_row = sub_df.loc[sub_df[headline].astype(float).idxmax()]
        best_precision_row = sub_df.loc[sub_df["Mean Prec"].astype(float).idxmax()]
        best_dr_row = sub_df.loc[sub_df["DR @.25"].astype(float).idxmax()]
        recall_range = (
            float(sub_df[headline].min()),
            float(sub_df[headline].max()),
        )
        bullets.append(
            f"`{group}` sweep: {headline} ranges from {recall_range[0]:.3f} to {recall_range[1]:.3f}; "
            f"best {headline} = {best_recall_row['Method']} ({best_recall_row['Label']})."
        )
        bullets.append(
            f"`{group}` sweep: best Mean Prec = {best_precision_row['Method']} ({best_precision_row['Label']}), "
            f"best DR @.25 = {best_dr_row['Method']} ({best_dr_row['Label']})."
        )
    bullets.append(
        "These sweeps are for benchmark robustness only; they are not presented as algorithm tuning."
    )
    return bullets


def _render_markdown(df: pd.DataFrame, recall_cols: list[str], bullets: list[str]) -> str:
    lines = [
        "# Robustness Check",
        "",
        "This sweep is benchmark-oriented: we test whether the qualitative conclusion is stable under nearby, reasonable hyperparameters.",
        "",
        df.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Summary",
        "",
    ]
    for bullet in bullets:
        lines.append(f"- {bullet}")
    lines += [
        "",
        "## Notes",
        "",
        f"- Reported recall columns: {', '.join(recall_cols)}.",
        "- `Full Union Recall (diag)` is diagnostic only and should not be treated as a headline metric.",
        "",
    ]
    return "\n".join(lines) + "\n"


def _excluded_attributes(cfg: dict) -> list[str]:
    excluded: list[str] = []
    if cfg["evaluation"].get("exclude_target_from_attribute_lift", True):
        excluded.append(cfg["data"]["target_attribute"])
    return excluded


if __name__ == "__main__":
    main()
