"""Evaluation framework for error mode discovery algorithms.

Terminology
-----------
* **Reference partition**: the full attribute-defined subgroup where the model
  underperforms, e.g. ``Male=1``.
* **Predicted partition**: a subgroup produced by a discovery algorithm.

Headline metrics
----------------
* **Precision**: mean fraction of each predicted partition that are errors
* **Recall@K slices**: fraction of all errors covered by the union of the top
  *K* highest-scoring predicted partitions
* **Error Concentration**: mean ``error_rate(partition) / error_rate(overall)``
* **Discovery Rate**: fraction of reference modes recovered at IoU threshold
* **Attribute Lift**: strongest attribute enrichment above the population

Secondary diagnostics
---------------------
* **Union Precision**: precision of the union of predicted partitions
* **Full Union Error Recall**: recall if every predicted partition is merged
* **Best Slice Error Recall**: best single-slice recall, useful to diagnose
  methods that return one large partition
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from .discovery.base import PredictedSlice


@dataclass
class ReferencePartition:
    """Full subgroup used as a reference error mode."""

    attribute: str
    value: int
    sample_indices: np.ndarray
    error_indices: np.ndarray
    error_rate: float
    error_lift: float
    group_size: int
    n_errors: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "attribute": self.attribute,
            "value": int(self.value),
            "size": int(self.group_size),
            "group_size": int(self.group_size),
            "n_errors": int(self.n_errors),
            "error_rate": float(self.error_rate),
            "error_lift": float(self.error_lift),
            "sample_indices": self.sample_indices.tolist(),
            "error_indices": self.error_indices.tolist(),
        }


def build_reference_partitions(
    cfg: dict,
    predictions: pd.DataFrame,
    split: str = "val",
) -> list[ReferencePartition]:
    """Construct reference partitions as full attribute-defined subgroups."""
    from .data import get_split

    sp = get_split(cfg["data"], split)
    attrs = sp.attributes.reset_index(drop=True)
    errors = _align_errors(predictions, n=len(attrs))

    target = cfg["data"]["target_attribute"]
    topk = int(cfg["evaluation"]["topk_reference_partitions"])
    min_size = int(cfg["evaluation"]["min_partition_size"])
    min_errors = int(cfg["evaluation"].get("min_error_count", 5))
    overall_error = float(errors.mean()) if len(errors) else 0.0

    candidates: list[ReferencePartition] = []
    for col in attrs.columns:
        if col == target:
            continue
        col_vals = attrs[col].to_numpy()
        for v in (0, 1):
            group_mask = col_vals == v
            group_size = int(group_mask.sum())
            if group_size < min_size:
                continue

            group_idx = np.where(group_mask)[0]
            error_idx = group_idx[errors[group_idx]]
            n_errors = int(len(error_idx))
            if n_errors < min_errors:
                continue

            err_rate = float(errors[group_idx].mean())
            err_lift = err_rate / overall_error if overall_error > 0 else 0.0
            candidates.append(
                ReferencePartition(
                    attribute=col,
                    value=int(v),
                    sample_indices=group_idx,
                    error_indices=error_idx,
                    error_rate=err_rate,
                    error_lift=err_lift,
                    group_size=group_size,
                    n_errors=n_errors,
                )
            )

    candidates.sort(
        key=lambda r: (r.error_rate, r.error_lift, r.n_errors, -r.group_size),
        reverse=True,
    )
    return candidates[:topk]


def _align_errors(predictions: pd.DataFrame, n: int) -> np.ndarray:
    """Project ``is_error`` onto the canonical row order (length *n*)."""
    err = np.zeros(n, dtype=bool)
    err[predictions["sample_idx"].to_numpy()] = predictions["is_error"].to_numpy()
    return err


def precision(predicted_indices: Iterable[int], errors: np.ndarray) -> float:
    """Fraction of the predicted partition that are actual errors."""
    arr = np.asarray(list(predicted_indices), dtype=int)
    if arr.size == 0:
        return 0.0
    return float(errors[arr].mean())


def error_recall(predicted_indices: Iterable[int], errors: np.ndarray) -> float:
    """Fraction of all errors captured by a single predicted partition."""
    total_errors = int(errors.sum())
    if total_errors == 0:
        return 0.0
    arr = np.asarray(list(predicted_indices), dtype=int)
    if arr.size == 0:
        return 0.0
    return float(errors[arr].sum()) / total_errors


def union_precision(predicted: Sequence[PredictedSlice], errors: np.ndarray) -> float:
    """Precision of the union of predicted partitions."""
    return precision(_union_indices(predicted), errors)


def union_error_recall(predicted: Sequence[PredictedSlice], errors: np.ndarray) -> float:
    """Fraction of all errors captured by the union of predicted partitions."""
    return error_recall(_union_indices(predicted), errors)


def topk_union_error_recall(
    predicted: Sequence[PredictedSlice],
    errors: np.ndarray,
    topk_slices: int,
) -> float:
    """Recall of the union of the top-K highest-scoring predicted partitions."""
    return error_recall(_union_indices(predicted[: max(int(topk_slices), 0)]), errors)


def topk_union_error_recall_map(
    predicted: Sequence[PredictedSlice],
    errors: np.ndarray,
    topk_values: Sequence[int],
) -> dict[int, float]:
    """Recall@K for a small set of ranking budgets."""
    ks = normalize_recall_ks(topk_values)
    return {k: topk_union_error_recall(predicted, errors, topk_slices=k) for k in ks}


def cumulative_union_error_recall(
    predicted: Sequence[PredictedSlice],
    errors: np.ndarray,
) -> list[float]:
    """Cumulative union recall after adding slices in descending score order."""
    if not predicted:
        return []
    cumulative: list[float] = []
    seen: set[int] = set()
    total_errors = int(errors.sum())
    if total_errors == 0:
        return [0.0 for _ in predicted]
    for p in predicted:
        seen.update(int(i) for i in p.sample_indices)
        idx = np.fromiter(seen, dtype=int) if seen else np.empty(0, dtype=int)
        cumulative.append(float(errors[idx].sum()) / total_errors if idx.size else 0.0)
    return cumulative


def _union_indices(predicted: Sequence[PredictedSlice]) -> np.ndarray:
    if not predicted:
        return np.empty(0, dtype=int)
    parts = [p.sample_indices for p in predicted if len(p.sample_indices) > 0]
    if not parts:
        return np.empty(0, dtype=int)
    merged = np.concatenate(parts)
    return np.unique(merged.astype(int))


def normalize_recall_ks(topk_values: int | Sequence[int] | None) -> list[int]:
    """Normalise Recall@K configuration into sorted positive unique integers."""
    if topk_values is None:
        return [3]
    if isinstance(topk_values, int):
        values = [topk_values]
    else:
        values = [int(v) for v in topk_values]
    clean = sorted({int(v) for v in values if int(v) > 0})
    return clean or [3]


def error_concentration(predicted_indices: Iterable[int], errors: np.ndarray) -> float:
    """error_rate(partition) / error_rate(overall).  1.0x = no better than random."""
    overall = float(errors.mean()) if len(errors) else 0.0
    if overall == 0:
        return 0.0
    arr = np.asarray(list(predicted_indices), dtype=int)
    if arr.size == 0:
        return 0.0
    return float(errors[arr].mean()) / overall


def slice_iou(a: Iterable[int], b: Iterable[int]) -> float:
    """Jaccard index between two sample-index sets."""
    sa, sb = set(int(x) for x in a), set(int(x) for x in b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / max(len(sa | sb), 1)


def discovery_rate(
    predicted: Sequence[PredictedSlice],
    reference: Sequence[ReferencePartition],
    iou_threshold: float = 0.25,
) -> float:
    """Fraction of reference partitions recovered by any predicted partition."""
    if not reference:
        return 0.0
    hit = 0
    for ref in reference:
        best = max(
            (slice_iou(p.sample_indices, ref.sample_indices) for p in predicted),
            default=0.0,
        )
        if best >= iou_threshold:
            hit += 1
    return hit / len(reference)


def attribute_lift(
    partition_indices: Iterable[int],
    all_attributes: pd.DataFrame,
    exclude_columns: Iterable[str] = (),
) -> tuple[float, str, int, list[dict[str, Any]]]:
    """Attribute enrichment of a partition above the population baseline.

    For a binary attribute, we measure how much more frequent one value becomes
    inside the partition relative to the population. The best attribute has:

        lift = max(
            frac(attr=1 | partition) - frac(attr=1 | population),
            frac(attr=0 | partition) - frac(attr=0 | population),
        )

    which simplifies to the strongest absolute shift in attribute prevalence.
    """
    idx = list(partition_indices)
    if not idx:
        return 0.0, "", 0, []

    exclude = set(exclude_columns)
    sub = all_attributes.iloc[idx]
    summaries: list[dict[str, Any]] = []
    for col in sub.columns:
        if col in exclude:
            continue

        part_frac_1 = float(sub[col].mean())
        pop_frac_1 = float(all_attributes[col].mean())
        if part_frac_1 >= pop_frac_1:
            value = 1
            partition_share = part_frac_1
            population_share = pop_frac_1
        else:
            value = 0
            partition_share = 1.0 - part_frac_1
            population_share = 1.0 - pop_frac_1

        summaries.append(
            {
                "attribute": col,
                "value": int(value),
                "partition_share": float(partition_share),
                "population_share": float(population_share),
                "lift": float(partition_share - population_share),
            }
        )

    summaries.sort(key=lambda d: (d["lift"], d["partition_share"], d["attribute"]), reverse=True)
    if not summaries:
        return 0.0, "", 0, []

    best = summaries[0]
    return float(best["lift"]), str(best["attribute"]), int(best["value"]), summaries


def purity_lift(
    partition_indices: Iterable[int],
    all_attributes: pd.DataFrame,
    exclude_columns: Iterable[str] = (),
) -> tuple[float, str]:
    """Backward-compatible wrapper around :func:`attribute_lift`."""
    lift, attr_name, _attr_value, _summaries = attribute_lift(
        partition_indices,
        all_attributes,
        exclude_columns=exclude_columns,
    )
    return lift, attr_name


def evaluate_all(
    predicted: list[PredictedSlice],
    reference: list[ReferencePartition],
    predictions: pd.DataFrame,
    all_attributes: pd.DataFrame,
    n_total: int,
    recall_topk_slices: int | Sequence[int] = (1, 3, 5),
    exclude_attributes: Iterable[str] = (),
    top_attribute_summaries: int = 3,
) -> dict[str, Any]:
    """Compute the full benchmark metrics for one discovery run."""
    errors = _align_errors(predictions, n=n_total)
    overall_err = float(errors.mean())

    dr_25 = discovery_rate(predicted, reference, iou_threshold=0.25)
    dr_50 = discovery_rate(predicted, reference, iou_threshold=0.50)

    per_pred = []
    for i, p in enumerate(predicted):
        ec = error_concentration(p.sample_indices, errors)
        prec = precision(p.sample_indices, errors)
        rec = error_recall(p.sample_indices, errors)
        lift, attr_name, attr_value, attr_summaries = attribute_lift(
            p.sample_indices,
            all_attributes,
            exclude_columns=exclude_attributes,
        )

        best_ref_iou, best_ref_error_iou, best_ref_label = 0.0, 0.0, None
        for ref in reference:
            group_iou = slice_iou(p.sample_indices, ref.sample_indices)
            error_iou = slice_iou(p.sample_indices, ref.error_indices)
            if group_iou > best_ref_iou:
                best_ref_iou = group_iou
                best_ref_label = f"{ref.attribute}={ref.value}"
            best_ref_error_iou = max(best_ref_error_iou, error_iou)

        per_pred.append(
            {
                "rank": i,
                "size": int(len(p.sample_indices)),
                "score": float(p.score),
                "precision": prec,
                "error_recall": rec,
                "error_concentration": ec,
                "attribute_lift": lift,
                "attribute_descriptor": f"{attr_name}={attr_value}" if attr_name else "",
                "top_attributes": attr_summaries[:top_attribute_summaries],
                "best_ref_iou": best_ref_iou,
                "best_ref_error_iou": best_ref_error_iou,
                "best_matching_ref": best_ref_label,
                # Backward-compatible aliases used by older docs/notebooks.
                "purity_lift": lift,
                "purity_attribute": attr_name,
            }
        )

    per_ref = []
    for ref in reference:
        best_iou, best_error_iou, best_idx = 0.0, 0.0, -1
        for i, p in enumerate(predicted):
            group_iou = slice_iou(p.sample_indices, ref.sample_indices)
            error_iou = slice_iou(p.sample_indices, ref.error_indices)
            if group_iou > best_iou:
                best_iou = group_iou
                best_idx = i
            best_error_iou = max(best_error_iou, error_iou)

        per_ref.append(
            {
                "attribute": ref.attribute,
                "value": ref.value,
                "size": ref.group_size,
                "group_size": ref.group_size,
                "n_errors": ref.n_errors,
                "error_rate": ref.error_rate,
                "error_lift": ref.error_lift,
                "best_iou": best_iou,
                "best_error_iou": best_error_iou,
                "best_pred_rank": best_idx,
            }
        )

    mean_ec = float(np.mean([d["error_concentration"] for d in per_pred])) if per_pred else 0.0
    mean_attr_lift = float(np.mean([d["attribute_lift"] for d in per_pred])) if per_pred else 0.0
    best_slice_recall = float(max((d["error_recall"] for d in per_pred), default=0.0))
    cumulative_recall = cumulative_union_error_recall(predicted, errors)
    cumulative_recall_curve = [
        {"rank": rank + 1, "recall": recall}
        for rank, recall in enumerate(cumulative_recall)
    ]
    full_union_recall = union_error_recall(predicted, errors)
    recall_ks = normalize_recall_ks(recall_topk_slices)
    recall_at_k = topk_union_error_recall_map(predicted, errors, recall_ks)
    headline_k = 3 if 3 in recall_at_k else recall_ks[min(1, len(recall_ks) - 1)]
    headline_recall = recall_at_k[headline_k]

    return {
        "overall_error_rate": overall_err,
        "n_predicted": len(predicted),
        "n_reference": len(reference),
        "reference_definition": "full attribute-defined subgroup",
        "recall_k_values": recall_ks,
        "headline_recall_k": int(headline_k),
        "recall_topk_slices": int(headline_k),
        "precision": float(np.mean([d["precision"] for d in per_pred])) if per_pred else 0.0,
        "union_precision": union_precision(predicted, errors),
        "recall_at_k": {str(k): float(v) for k, v in recall_at_k.items()},
        "topk_union_error_recall": float(headline_recall),
        "full_union_error_recall": full_union_recall,
        "cumulative_union_error_recall_by_rank": cumulative_recall,
        "cumulative_union_error_recall_curve": cumulative_recall_curve,
        "best_slice_error_recall": best_slice_recall,
        "mean_error_concentration": mean_ec,
        "discovery_rate_iou25": dr_25,
        "discovery_rate_iou50": dr_50,
        "mean_attribute_lift": mean_attr_lift,
        "per_predicted_partition": per_pred,
        "per_reference_partition": per_ref,
        # Backward-compatible aliases used by older docs/notebooks.
        "union_error_recall": full_union_recall,
        "best_error_recall": best_slice_recall,
        "mean_purity_lift": mean_attr_lift,
    }
