"""Floor baseline: random partition.

Assigns each sample to one of K groups uniformly at random.
Score = mean loss of the group (so higher-loss groups rank first).

Exists solely as a sanity check for the evaluation metrics — any metric
that gives Random a high score is broken.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import ErrorModeDiscovery, PredictedSlice


class RandomDiscovery(ErrorModeDiscovery):
    name = "random"

    def discover(
        self, predictions: pd.DataFrame, features: np.ndarray
    ) -> list[PredictedSlice]:
        rng = np.random.default_rng(seed=0)
        sample_idx = predictions["sample_idx"].to_numpy()
        loss = predictions["loss"].to_numpy()
        assignments = rng.integers(0, self.num_slices, size=len(sample_idx))

        slices: list[PredictedSlice] = []
        for k in range(self.num_slices):
            mask = assignments == k
            if mask.sum() == 0:
                continue
            slices.append(
                PredictedSlice(
                    sample_indices=sample_idx[mask],
                    score=float(loss[mask].mean()),
                    metadata={"method": self.name, "group": int(k), "size": int(mask.sum())},
                )
            )
        return slices
