"""End-to-end smoke test with synthetic data — runs without CelebA.

Validates the entire pipeline (model → inference → discovery × 4 → evaluation)
using a tiny random dataset so that:
    * CI / local ``pytest`` passes in < 10 seconds
    * Any import or API breakage is caught immediately

Run:
    pytest tests/test_smoke.py -v
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.discovery import ALL_METHODS, build
from src.discovery.base import PredictedSlice
from src.evaluation import (
    ReferencePartition,
    cumulative_union_error_recall,
    discovery_rate,
    error_concentration,
    error_recall,
    evaluate_all,
    normalize_recall_ks,
    precision,
    purity_lift,
    slice_iou,
    topk_union_error_recall,
    topk_union_error_recall_map,
    union_error_recall,
    union_precision,
)
from src.models import BinaryClassifier


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
N_SAMPLES = 200
FEAT_DIM = 32
NUM_ATTRS = 5


@pytest.fixture()
def synthetic_predictions() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    labels = rng.integers(0, 2, size=N_SAMPLES)
    preds = labels.copy()
    error_idx = rng.choice(N_SAMPLES, size=N_SAMPLES // 5, replace=False)
    preds[error_idx] = 1 - preds[error_idx]
    loss = np.where(preds != labels, rng.uniform(1.0, 3.0, N_SAMPLES), rng.uniform(0.0, 0.3, N_SAMPLES))

    feats = rng.standard_normal((N_SAMPLES, FEAT_DIM)).astype(np.float32)
    df = pd.DataFrame({
        "sample_idx": np.arange(N_SAMPLES),
        "label": labels,
        "pred": preds,
        "loss": loss,
        "prob_0": 1.0 - loss / 4.0,
        "prob_1": loss / 4.0,
        "is_error": preds != labels,
    })
    feat_df = pd.DataFrame(feats, columns=[f"f{i}" for i in range(FEAT_DIM)])
    return pd.concat([df, feat_df], axis=1)


@pytest.fixture()
def synthetic_attributes() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    cols = {f"attr_{i}": rng.integers(0, 2, size=N_SAMPLES) for i in range(NUM_ATTRS)}
    return pd.DataFrame(cols)


@pytest.fixture()
def synthetic_features(synthetic_predictions) -> np.ndarray:
    feat_cols = [c for c in synthetic_predictions.columns if c.startswith("f") and c[1:].isdigit()]
    return synthetic_predictions[feat_cols].to_numpy(dtype=np.float32)


# ---------------------------------------------------------------------------
# Model smoke test
# ---------------------------------------------------------------------------
class TestModel:
    def test_forward_shape(self):
        model = BinaryClassifier(pretrained=False, freeze_backbone=True)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, 2)

    def test_feature_shape(self):
        model = BinaryClassifier(pretrained=False, freeze_backbone=True)
        x = torch.randn(2, 3, 224, 224)
        feats = model.forward_features(x)
        assert feats.shape == (2, 512)


# ---------------------------------------------------------------------------
# Discovery smoke tests — every algorithm runs without crashing
# ---------------------------------------------------------------------------
class TestDiscovery:
    @pytest.mark.parametrize("method", ALL_METHODS)
    def test_algorithm_returns_slices(self, method, synthetic_predictions, synthetic_features):
        cfg = {
            "num_slices": 4,
            "loss_only": {"top_fraction": 0.3},
            "loss_cluster": {"top_loss_fraction": 0.3, "feature_dim_reduce": 8},
            "feature_gmm": {"n_components_per_class": 2, "feature_dim_reduce": 8},
        }
        algo = build(method, cfg)
        meta = synthetic_predictions.drop(
            columns=[c for c in synthetic_predictions.columns if c.startswith("f") and c[1:].isdigit()]
        )
        slices = algo(meta, synthetic_features)
        assert isinstance(slices, list)
        assert len(slices) > 0
        for s in slices:
            assert isinstance(s, PredictedSlice)
            assert len(s.sample_indices) > 0


# ---------------------------------------------------------------------------
# Metric unit tests
# ---------------------------------------------------------------------------
class TestMetrics:
    def test_slice_iou_perfect(self):
        assert slice_iou([1, 2, 3], [1, 2, 3]) == 1.0

    def test_slice_iou_disjoint(self):
        assert slice_iou([1, 2], [3, 4]) == 0.0

    def test_precision_all_errors(self):
        errors = np.array([True, True, True, False, False])
        assert precision([0, 1, 2], errors) == 1.0

    def test_error_recall_partial(self):
        errors = np.array([True, True, False, False])
        assert error_recall([0], errors) == 0.5

    def test_union_error_recall_partial(self):
        errors = np.array([True, True, False, False])
        pred = [
            PredictedSlice(sample_indices=np.array([0]), score=1.0),
            PredictedSlice(sample_indices=np.array([1, 2]), score=0.5),
        ]
        assert union_error_recall(pred, errors) == 1.0

    def test_topk_union_error_recall_partial(self):
        errors = np.array([True, True, False, False])
        pred = [
            PredictedSlice(sample_indices=np.array([0]), score=1.0),
            PredictedSlice(sample_indices=np.array([1, 2]), score=0.5),
        ]
        assert topk_union_error_recall(pred, errors, topk_slices=1) == 0.5
        assert topk_union_error_recall(pred, errors, topk_slices=2) == 1.0

    def test_cumulative_union_error_recall(self):
        errors = np.array([True, True, False, False])
        pred = [
            PredictedSlice(sample_indices=np.array([0]), score=1.0),
            PredictedSlice(sample_indices=np.array([1, 2]), score=0.5),
        ]
        assert cumulative_union_error_recall(pred, errors) == [0.5, 1.0]

    def test_normalize_recall_ks(self):
        assert normalize_recall_ks([5, 3, 1, 3]) == [1, 3, 5]

    def test_topk_union_error_recall_map(self):
        errors = np.array([True, True, False, False])
        pred = [
            PredictedSlice(sample_indices=np.array([0]), score=1.0),
            PredictedSlice(sample_indices=np.array([1, 2]), score=0.5),
        ]
        assert topk_union_error_recall_map(pred, errors, [1, 2]) == {1: 0.5, 2: 1.0}

    def test_union_precision(self):
        errors = np.array([True, True, False, False])
        pred = [
            PredictedSlice(sample_indices=np.array([0]), score=1.0),
            PredictedSlice(sample_indices=np.array([1, 2]), score=0.5),
        ]
        assert union_precision(pred, errors) == pytest.approx(2 / 3)

    def test_error_concentration_above_one(self):
        errors = np.array([True, True, False, False, False, False, False, False, False, False])
        ec = error_concentration([0, 1], errors)
        assert ec > 1.0

    def test_purity_lift(self):
        pop = pd.DataFrame({"a": [1, 1, 0, 0, 0, 0, 0, 0], "b": [0, 1, 0, 1, 0, 1, 0, 1]})
        lift, attr = purity_lift([0, 1], pop)
        assert lift > 0.0
        assert attr == "a"

    def test_discovery_rate(self):
        pred = [PredictedSlice(sample_indices=np.array([0, 1, 2]), score=1.0)]
        ref = [
            ReferencePartition(
                attribute="a",
                value=1,
                sample_indices=np.array([0, 1, 2]),
                error_indices=np.array([0, 1]),
                error_rate=0.5,
                error_lift=2.0,
                group_size=3,
                n_errors=2,
            )
        ]
        assert discovery_rate(pred, ref, iou_threshold=0.5) == 1.0


# ---------------------------------------------------------------------------
# Full pipeline integration
# ---------------------------------------------------------------------------
class TestEvaluateAll:
    def test_returns_all_keys(self, synthetic_predictions, synthetic_attributes):
        feat_cols = [c for c in synthetic_predictions.columns if c.startswith("f") and c[1:].isdigit()]
        feats = synthetic_predictions[feat_cols].to_numpy(dtype=np.float32)
        meta = synthetic_predictions.drop(columns=feat_cols)

        cfg = {"num_slices": 3, "loss_cluster": {"top_loss_fraction": 0.3, "feature_dim_reduce": 8}}
        algo = build("loss_cluster", cfg)
        slices = algo(meta, feats)

        # Match production semantics: reference = full attribute subgroup
        err = meta["is_error"].to_numpy()
        ref_pair = None
        for col in synthetic_attributes.columns:
            for v in (0, 1):
                gmask = synthetic_attributes[col].to_numpy() == v
                gidx = np.where(gmask)[0]
                eidx = gidx[err[gidx]]
                if len(eidx) >= 5:
                    ref_pair = ReferencePartition(
                        attribute=col,
                        value=int(v),
                        sample_indices=gidx,
                        error_indices=eidx,
                        error_rate=float(err[gmask].mean()),
                        error_lift=2.0,
                        group_size=int(gmask.sum()),
                        n_errors=int(len(eidx)),
                    )
                    break
            if ref_pair is not None:
                break
        assert ref_pair is not None
        ref = [ref_pair]

        result = evaluate_all(
            slices, ref, meta,
            all_attributes=synthetic_attributes,
            n_total=N_SAMPLES,
            recall_topk_slices=[1, 2, 5],
        )
        for key in (
            "precision", "union_precision", "topk_union_error_recall",
            "full_union_error_recall",
            "best_slice_error_recall", "mean_error_concentration",
            "discovery_rate_iou25", "discovery_rate_iou50", "mean_attribute_lift",
        ):
            assert key in result, f"Missing key: {key}"
            assert isinstance(result[key], float)
        assert result["recall_topk_slices"] == 2
        assert result["recall_k_values"] == [1, 2, 5]
        assert set(result["recall_at_k"].keys()) == {"1", "2", "5"}
        assert isinstance(result["cumulative_union_error_recall_by_rank"], list)
