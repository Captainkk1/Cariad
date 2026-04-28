from __future__ import annotations

import numpy as np
import pandas as pd

from src.discovery.base import PredictedSlice
from src.evaluation import (
    ReferencePartition,
    attribute_lift,
    discovery_rate,
    evaluate_all,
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
        exclude_attributes=["target"],
        top_attribute_summaries=2,
    )

    top = result["per_predicted_partition"][0]["top_attributes"][0]
    assert top["attribute"] == "explain_attr"
    assert result["union_error_recall"] == 1.0
