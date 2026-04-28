from __future__ import annotations

import numpy as np
import pandas as pd

from src.discovery.base import PredictedSlice
from src.evaluation import (
    ReferencePartition,
    attribute_lift,
    cumulative_union_error_recall,
    discovery_rate,
    evaluate_all,
    normalize_recall_ks,
    topk_union_error_recall,
    topk_union_error_recall_map,
    union_error_recall,
)


def test_attribute_lift_detects_enriched_value():
    attrs = pd.DataFrame(
        {
            "rare_attr": [1, 1, 1, 0, 0, 0, 0, 0],
            "balanced": [1, 0, 1, 0, 1, 0, 1, 0],
            "target": [1, 1, 1, 1, 0, 0, 0, 0],
        }
    )
    lift, attr, value, summaries = attribute_lift([0, 1, 2], attrs, exclude_columns=["target"])
    assert lift > 0.0
    assert attr == "rare_attr"
    assert value == 1
    assert summaries[0]["lift"] == lift


def test_union_error_recall_uses_partition_union():
    errors = np.array([True, True, False, False, True])
    predicted = [
        PredictedSlice(sample_indices=np.array([0, 2]), score=1.0),
        PredictedSlice(sample_indices=np.array([1, 4]), score=0.8),
    ]
    assert union_error_recall(predicted, errors) == 1.0


def test_topk_union_error_recall_only_uses_top_ranked_slices():
    errors = np.array([True, True, False, False, True])
    predicted = [
        PredictedSlice(sample_indices=np.array([0, 2]), score=1.0),
        PredictedSlice(sample_indices=np.array([1, 4]), score=0.8),
    ]
    assert topk_union_error_recall(predicted, errors, topk_slices=1) == 1 / 3
    assert topk_union_error_recall(predicted, errors, topk_slices=2) == 1.0


def test_cumulative_union_error_recall_tracks_growth():
    errors = np.array([True, True, False, False, True])
    predicted = [
        PredictedSlice(sample_indices=np.array([0, 2]), score=1.0),
        PredictedSlice(sample_indices=np.array([1, 4]), score=0.8),
    ]
    assert cumulative_union_error_recall(predicted, errors) == [1 / 3, 1.0]


def test_normalize_recall_ks_sorts_and_deduplicates():
    assert normalize_recall_ks([5, 1, 3, 3]) == [1, 3, 5]
    assert normalize_recall_ks(3) == [3]


def test_topk_union_error_recall_map_returns_all_requested_budgets():
    errors = np.array([True, True, False, False, True])
    predicted = [
        PredictedSlice(sample_indices=np.array([0, 2]), score=1.0),
        PredictedSlice(sample_indices=np.array([1, 4]), score=0.8),
    ]
    assert topk_union_error_recall_map(predicted, errors, [1, 2]) == {1: 1 / 3, 2: 1.0}


def test_discovery_rate_matches_full_group_overlap():
    predicted = [PredictedSlice(sample_indices=np.array([1, 2, 3]), score=1.0)]
    reference = [
        ReferencePartition(
            attribute="group",
            value=1,
            sample_indices=np.array([1, 2, 3]),
            error_indices=np.array([2, 3]),
            error_rate=0.5,
            error_lift=2.0,
            group_size=3,
            n_errors=2,
        )
    ]
    assert discovery_rate(predicted, reference, iou_threshold=0.5) == 1.0


def test_evaluate_all_excludes_target_attribute_from_interpretation():
    meta = pd.DataFrame(
        {
            "sample_idx": np.arange(6),
            "label": [1, 1, 1, 0, 0, 0],
            "pred": [0, 0, 1, 0, 0, 0],
            "loss": [2.0, 1.8, 0.1, 0.1, 0.1, 0.1],
            "prob_0": [0.8, 0.7, 0.2, 0.9, 0.9, 0.9],
            "prob_1": [0.2, 0.3, 0.8, 0.1, 0.1, 0.1],
            "is_error": [True, True, False, False, False, False],
        }
    )
    attrs = pd.DataFrame(
        {
            "target": [1, 1, 1, 0, 0, 0],
            "explain_attr": [1, 1, 0, 0, 0, 0],
        }
    )
    predicted = [PredictedSlice(sample_indices=np.array([0, 1]), score=1.0)]
    reference = [
        ReferencePartition(
            attribute="explain_attr",
            value=1,
            sample_indices=np.array([0, 1, 2]),
            error_indices=np.array([0, 1]),
            error_rate=2 / 3,
            error_lift=2.0,
            group_size=3,
            n_errors=2,
        )
    ]

    result = evaluate_all(
        predicted,
        reference,
        meta,
        all_attributes=attrs,
        n_total=len(meta),
        recall_topk_slices=[1, 3, 5],
        exclude_attributes=["target"],
        top_attribute_summaries=2,
    )

    top = result["per_predicted_partition"][0]["top_attributes"][0]
    assert top["attribute"] == "explain_attr"
    assert result["recall_at_k"] == {"1": 1.0, "3": 1.0, "5": 1.0}
    assert result["topk_union_error_recall"] == 1.0
    assert result["full_union_error_recall"] == 1.0
    assert result["recall_topk_slices"] == 3
