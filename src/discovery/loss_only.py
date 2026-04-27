"""Simplest non-trivial algorithm: top-loss partition.

Sort all samples by cross-entropy loss descending, take the top ``top_fraction``
as a single "error partition".  No features, no clustering, one hyperparameter.

This directly answers PDF Hint 2: "the simplest error mode discovery algorithm
you can think of — any algorithm that outputs data partitions."
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import ErrorModeDiscovery, PredictedSlice


class LossOnlyDiscovery(ErrorModeDiscovery):
    name = "loss_only"

    def discover(
        self, predictions: pd.DataFrame, features: np.ndarray
    ) -> list[PredictedSlice]:
        params = self.cfg.get("loss_only", {})
        top_frac = float(params.get("top_fraction", 0.20))

        loss = predictions["loss"].to_numpy()
        sample_idx = predictions["sample_idx"].to_numpy()
        n_select = max(1, int(len(loss) * top_frac))

        topk = np.argpartition(-loss, n_select - 1)[:n_select]
        return [
            PredictedSlice(
                sample_indices=sample_idx[topk],
                score=float(loss[topk].mean()),
                metadata={
                    "method": self.name,
                    "top_fraction": top_frac,
                    "size": int(n_select),
                },
            )
        ]
