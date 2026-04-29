"""Export qualitative slice image grids for the presentation.

Default outputs:
    outputs/<run_name>/grid_loss_cluster_slice0_<split>.png
    outputs/<run_name>/grid_loss_cluster_slice2_<split>.png
    outputs/<run_name>/grid_feature_gmm_slice0_<split>.png

Usage:
    python scripts/07_export_slice_grids.py --config configs/server.yaml --split val
    python scripts/07_export_slice_grids.py --config configs/server.yaml --split val \
        --spec loss_cluster:0 --spec feature_gmm:0
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import get_split  # noqa: E402
from src.utils import get_run_dir, load_config, setup_logging  # noqa: E402

log = logging.getLogger("export_slice_grids")

DEFAULT_SPECS = ["loss_cluster:0", "loss_cluster:2", "feature_gmm:0"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/server.yaml")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--spec", action="append", default=None, help="method:rank, e.g. loss_cluster:2")
    parser.add_argument("--images-per-grid", type=int, default=9)
    parser.add_argument("--cols", type=int, default=3)
    parser.add_argument(
        "--sampling",
        choices=["mixed", "errors_first", "first"],
        default="mixed",
        help="How to choose images from a slice for presentation.",
    )
    parser.add_argument(
        "--export-all-pages",
        action="store_true",
        help="Also export paginated contact sheets covering the whole slice.",
    )
    parser.add_argument(
        "--images-per-page",
        type=int,
        default=49,
        help="Images per page when --export-all-pages is enabled.",
    )
    parser.add_argument(
        "--page-cols",
        type=int,
        default=7,
        help="Columns per page when --export-all-pages is enabled.",
    )
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    specs = args.spec or DEFAULT_SPECS
    run_dir = get_run_dir(cfg)
    sp = get_split(cfg["data"], args.split)
    predictions_path = run_dir / f"predictions_{args.split}.parquet"
    if not predictions_path.exists():
        raise FileNotFoundError(
            f"Missing {predictions_path.name}. Run training/inference first."
        )
    pred_meta = pd.read_parquet(
        predictions_path,
        columns=["sample_idx", "label", "pred", "is_error", "loss"],
    ).set_index("sample_idx")

    target_attr = cfg["data"]["target_attribute"]
    for spec in specs:
        method, rank = _parse_spec(spec)
        metrics_path = run_dir / f"metrics_{method}_{args.split}.json"
        slices_path = run_dir / f"predicted_slices_{method}_{args.split}.json"
        if not metrics_path.exists() or not slices_path.exists():
            raise FileNotFoundError(
                f"Missing {metrics_path.name} or {slices_path.name}. Run compare/evaluate first."
            )

        metrics = _load_json(metrics_path)
        slices = _load_json(slices_path)
        pred = metrics["per_predicted_partition"][rank]
        sl = slices[rank]
        selected = _select_sample_indices(
            pred_meta=pred_meta,
            sample_indices=sl["sample_indices"],
            n_show=max(args.images_per_grid, 1),
            strategy=args.sampling,
        )

        out_path = run_dir / f"grid_{method}_slice{rank}_{args.split}.png"
        _export_grid(
            out_path=out_path,
            split_meta=sp,
            pred_meta=pred_meta,
            sample_indices=selected,
            title=_build_title(method, rank, pred),
            subtitle_lines=_build_subtitle(pred, target_attr, args.sampling),
            cols=max(args.cols, 1),
            target_attr=target_attr,
        )
        log.info("Saved grid -> %s", out_path)

        if args.export_all_pages:
            ordered_all = _ordered_sample_indices(
                pred_meta=pred_meta,
                sample_indices=sl["sample_indices"],
                strategy="errors_first",
            )
            _export_paginated_grids(
                run_dir=run_dir,
                method=method,
                rank=rank,
                split=args.split,
                split_meta=sp,
                pred_meta=pred_meta,
                ordered_sample_indices=ordered_all,
                base_title=_build_title(method, rank, pred),
                subtitle_lines=_build_subtitle(pred, target_attr, "errors_first"),
                images_per_page=max(args.images_per_page, 1),
                cols=max(args.page_cols, 1),
                target_attr=target_attr,
            )


def _parse_spec(spec: str) -> tuple[str, int]:
    if ":" not in spec:
        raise ValueError(f"Bad spec {spec!r}; expected method:rank")
    method, rank = spec.split(":", 1)
    return method, int(rank)


def _load_json(path: Path) -> dict | list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_title(method: str, rank: int, pred: dict) -> str:
    return (
        f"{method} slice {rank} | n={pred['size']} | "
        f"prec={pred['precision']:.3f} | err_conc={pred['error_concentration']:.2f}x"
    )


def _build_subtitle(pred: dict, target_attr: str, sampling: str) -> list[str]:
    attrs = pred.get("top_attributes", [])[:3]
    attr_text = ", ".join(f"{a['attribute']}={a['value']}" for a in attrs) if attrs else "no attribute summary"
    return [
        f"best ref: {pred.get('best_matching_ref') or '--'} | group IoU={pred['best_ref_iou']:.3f}",
        f"top attrs: {attr_text}",
        f"tiles show y / pred / err for target: {target_attr} | sampling={sampling}",
    ]


def _select_sample_indices(
    pred_meta: pd.DataFrame,
    sample_indices: list[int],
    n_show: int,
    strategy: str,
) -> list[int]:
    ordered = _ordered_sample_indices(pred_meta, sample_indices, strategy)
    return ordered[:n_show]


def _ordered_sample_indices(
    pred_meta: pd.DataFrame,
    sample_indices: list[int],
    strategy: str,
) -> list[int]:
    idx = [int(i) for i in sample_indices]
    if strategy == "first":
        return idx

    sub = pred_meta.loc[idx].copy()
    sub["sample_idx"] = sub.index.astype(int)

    err_df = sub[sub["is_error"]].sort_values(["loss", "sample_idx"], ascending=[False, True])
    ok_df = sub[~sub["is_error"]].sort_values(["loss", "sample_idx"], ascending=[False, True])

    if strategy == "errors_first":
        chosen = pd.concat([err_df, ok_df], axis=0)
        return chosen["sample_idx"].astype(int).tolist()

    # mixed: show both failure examples and in-slice context.
    n_show = len(idx)
    n_err = min(len(err_df), math.ceil(n_show / 2))
    n_ok = min(len(ok_df), n_show - n_err)

    chosen_parts = [err_df.head(n_err), ok_df.head(n_ok)]
    chosen = pd.concat(chosen_parts, axis=0)

    if len(chosen) < n_show:
        used = set(chosen["sample_idx"].astype(int).tolist())
        remainder = sub.loc[~sub["sample_idx"].isin(used)].sort_values(
            ["is_error", "loss", "sample_idx"],
            ascending=[False, False, True],
        )
        chosen = pd.concat([chosen, remainder.head(n_show - len(chosen))], axis=0)

    return chosen["sample_idx"].head(n_show).astype(int).tolist()


def _export_grid(
    out_path: Path,
    split_meta,
    pred_meta: pd.DataFrame,
    sample_indices: list[int],
    title: str,
    subtitle_lines: list[str],
    cols: int,
    target_attr: str,
) -> None:
    n = len(sample_indices)
    rows = max(1, math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.35))
    if not isinstance(axes, (list, tuple)):
        try:
            axes = axes.flatten()
        except AttributeError:
            axes = [axes]
    else:
        flat = []
        for ax in axes:
            try:
                flat.extend(ax.flatten())
            except AttributeError:
                flat.append(ax)
        axes = flat

    for ax, idx in zip(axes, sample_indices):
        fn = split_meta.filenames[idx]
        img = Image.open(split_meta.image_dir / fn).convert("RGB")
        row = pred_meta.loc[int(idx)]
        label = int(row["label"])
        pred = int(row["pred"])
        is_error = bool(row["is_error"])
        ax.imshow(img)
        ax.set_title(
            f"y={label} pred={pred} err={int(is_error)}",
            fontsize=8,
            color=("crimson" if is_error else "black"),
        )
        ax.axis("off")

    for ax in axes[len(sample_indices):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=12, y=0.98)
    fig.text(0.5, 0.93, subtitle_lines[0], ha="center", va="top", fontsize=9)
    fig.text(0.5, 0.90, subtitle_lines[1], ha="center", va="top", fontsize=9)
    fig.text(0.5, 0.87, subtitle_lines[2], ha="center", va="top", fontsize=9)
    plt.tight_layout(rect=[0.02, 0.04, 0.98, 0.83])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _export_paginated_grids(
    run_dir: Path,
    method: str,
    rank: int,
    split: str,
    split_meta,
    pred_meta: pd.DataFrame,
    ordered_sample_indices: list[int],
    base_title: str,
    subtitle_lines: list[str],
    images_per_page: int,
    cols: int,
    target_attr: str,
) -> None:
    total = len(ordered_sample_indices)
    n_pages = math.ceil(total / images_per_page)
    for page_idx in range(n_pages):
        start = page_idx * images_per_page
        end = min((page_idx + 1) * images_per_page, total)
        chunk = ordered_sample_indices[start:end]
        out_path = run_dir / f"grid_{method}_slice{rank}_{split}_page{page_idx+1:02d}.png"
        page_title = f"{base_title} | page {page_idx+1}/{n_pages} | shown={start+1}-{end} of {total}"
        _export_grid(
            out_path=out_path,
            split_meta=split_meta,
            pred_meta=pred_meta,
            sample_indices=chunk,
            title=page_title,
            subtitle_lines=subtitle_lines,
            cols=cols,
            target_attr=target_attr,
        )
        log.info("Saved paginated grid -> %s", out_path)


if __name__ == "__main__":
    main()
