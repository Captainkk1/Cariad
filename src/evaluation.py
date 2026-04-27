"""Evaluation framework for error mode discovery algorithms.

Terminology:
    * **Reference partition** — the *error subset* of an attribute-defined
      subgroup.  E.g. for ``Male=1`` the reference partition is
      ``{samples where Male=1 AND is_error=True}``.  This keeps reference
      and predicted partitions at comparable scale so IoU is meaningful.
    * **Predicted partition** — the output of a discovery algorithm.

Metrics (5 headline):
    * Precision          — fraction of predicted partition that are errors
    * Error Recall       — best single-partition recall (not union)
    * Error Concentration — error_rate(partition) / error_rate(overall)
    * Discovery Rate     — fraction of reference modes recovered (IoU >= t)
    * Purity Lift        — attribute homogeneity above population baseline
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .data import get_split
from .discovery.base import PredictedSlice

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reference partitions
# ---------------------------------------------------------------------------
@dataclass
class ReferencePartition:
    """Error subset of an attribute-defined subgroup."""

    attribute: str
    value: int
    sample_indices: np.ndarray   # only the ERROR samples in this attribute group
    error_rate: float            # error rate of the full attribute group
    group_size: int              # size of the full attribute group
    size: int                    # number of errors in this group

    def to_dict(self) -> dict:
        return {
            "attribute": self.attribute,
            "value": int(self.value),
            "size": int(self.size),
            "group_size": int(self.group_size),
            "error_rate": float(self.error_rate),
            "sample_indices": self.sample_indices.tolist(),
        }


def build_reference_partitions(
    cfg: dict,
    predictions: pd.DataFrame,
    split: str = "val",
) -> list[ReferencePartition]:
    """Construct reference partitions = error subsets of attribute groups."""
    sp = get_split(cfg["data"], split)
    attrs = sp.attributes.reset_index(drop=True)
    errors = _align_errors(predictions, n=len(attrs))

    target = cfg["data"]["target_attribute"]
    topk = int(cfg["evaluation"]["topk_reference_partitions"])
    min_size = int(cfg["evaluation"]["min_partition_size"])

    candidates: list[ReferencePartition] = []
    for col in attrs.columns:
        if col == target:
            continue
        col_vals = attrs[col].to_numpy()
        for v in (0, 1):
            group_mask = col_vals == v
            if group_mask.sum() < min_size:
                continue
            group_idx = np.where(group_mask)[0]
            err_rate = float(errors[group_idx].mean())
            error_idx = group_idx[errors[group_idx]]
            if len(error_idx) < 5:
                continue
            candidates.append(
                ReferencePartition(
                    attribute=col,
                    value=int(v),
                    sample_indices=error_idx,
                    error_rate=err_rate,
                    group_size=int(group_mask.sum()),
                    size=int(len(error_idx)),
                )
            )
    candidates.sort(key=lambda r: r.error_rate, reverse=True)
    return candidates[:topk]


# ---------------------------------------------------------------------------
# Individual metrics
# ---------------------------------------------------------------------------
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
    """Fraction of all errors captured by the predicted partition."""
    total_errors = int(errors.sum())
    if total_errors == 0:
        return 0.0
    arr = np.asarray(list(predicted_indices), dtype=int)
    if arr.size == 0:
        return 0.0
    return float(errors[arr].sum()) / total_errors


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
    predicted: list[PredictedSlice],
    reference: list[ReferencePartition],
    iou_threshold: float = 0.25,
) -> float:
    """Fraction of reference partitions 'recovered' by any predicted partition."""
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


def purity_lift(
    partition_indices: Iterable[int],
    all_attributes: pd.DataFrame,
) -> tuple[float, str]:
    """Attribute homogeneity of a partition *above population baseline*.

    For each attribute, compute how much more homogeneous the partition is
    compared to the overall population.  Returns the best lift and the
    corresponding attribute name.

    lift = purity(partition) - purity(population)
    where purity = max(frac, 1-frac)

    A random partition has lift ~ 0.  A partition that perfectly isolates
    an attribute subgroup has lift up to 0.5.
    """
    idx = list(partition_indices)
    if not idx:
        return 0.0, ""
    sub = all_attributes.iloc[idx]
    best_lift, best_attr = 0.0, ""
    for col in sub.columns:
        part_frac = float(sub[col].mean())
        pop_frac = float(all_attributes[col].mean())
        part_purity = max(part_frac, 1.0 - part_frac)
        pop_purity = max(pop_frac, 1.0 - pop_frac)
        lift = part_purity - pop_purity
        if lift > best_lift:
            best_lift = lift
            best_attr = col
    return float(best_lift), best_attr


# ---------------------------------------------------------------------------
# Top-level evaluation
# ---------------------------------------------------------------------------
def evaluate_all(
    predicted: list[PredictedSlice],
    reference: list[ReferencePartition],
    predictions: pd.DataFrame,
    all_attributes: pd.DataFrame,
    n_total: int,
) -> dict[str, Any]:
    """Compute the full 5-metric bundle for one discovery run."""
    errors = _align_errors(predictions, n=n_total)
    overall_err = float(errors.mean())

    # Discovery Rate
    dr_25 = discovery_rate(predicted, reference, iou_threshold=0.25)
    dr_50 = discovery_rate(predicted, reference, iou_threshold=0.50)

    # Per-predicted-partition details
    per_pred = []
    for i, p in enumerate(predicted):
        ec = error_concentration(p.sample_indices, errors)
        prec = precision(p.sample_indices, errors)
        rec = error_recall(p.sample_indices, errors)
        pl_score, pl_attr = purity_lift(p.sample_indices, all_attributes)

        best_ref_iou, best_ref_label = 0.0, None
        for ref in reference:
            iou = slice_iou(p.sample_indices, ref.sample_indices)
            if iou > best_ref_iou:
                best_ref_iou = iou
                best_ref_label = f"{ref.attribute}={ref.value}"

        per_pred.append(
            {
                "rank": i,
                "size": int(len(p.sample_indices)),
                "score": p.score,
                "precision": prec,
                "error_recall": rec,
                "error_concentration": ec,
                "purity_lift": pl_score,
                "purity_attribute": pl_attr,
                "best_ref_iou": best_ref_iou,
                "best_matching_ref": best_ref_label,
            }
        )

    # Per-reference-partition details
    per_ref = []
    for ref in reference:
        best_iou, best_idx = 0.0, -1
        for i, p in enumerate(predicted):
            iou = slice_iou(p.sample_indices, ref.sample_indices)
            if iou > best_iou:
                best_iou = iou
                best_idx = i
        per_ref.append(
            {
                "attribute": ref.attribute,
                "value": ref.value,
                "size": ref.size,
                "group_size": ref.group_size,
                "error_rate": ref.error_rate,
                "best_iou": best_iou,
                "best_pred_rank": best_idx,
            }
        )

    mean_ec = float(np.mean([d["error_concentration"] for d in per_pred])) if per_pred else 0.0
    mean_pl = float(np.mean([d["purity_lift"] for d in per_pred])) if per_pred else 0.0
    best_recall = float(max((d["error_recall"] for d in per_pred), default=0.0))

    return {
        "overall_error_rate": overall_err,
        "n_predicted": len(predicted),
        "n_reference": len(reference),
        # --- 5 headline metrics ---
        "precision": float(np.mean([d["precision"] for d in per_pred])) if per_pred else 0.0,
        "best_error_recall": best_recall,
        "mean_error_concentration": mean_ec,
        "discovery_rate_iou25": dr_25,
        "discovery_rate_iou50": dr_50,
        "mean_purity_lift": mean_pl,
        # --- per-partition detail ---
        "per_predicted_partition": per_pred,
        "per_reference_partition": per_ref,
    }
