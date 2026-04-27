"""Common types and base class for error mode discovery algorithms."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class PredictedSlice:
    """A predicted error slice = a (potentially soft) subset of samples.

    Attributes
    ----------
    sample_indices :
        Hard membership; ``sample_idx`` values from the predictions DataFrame.
    score :
        How "erroneous" the algorithm thinks this slice is. Higher = worse.
        Used for ranking when more slices are output than needed.
    metadata :
        Free-form info (cluster id, centroid, description, ...).
    """

    sample_indices: np.ndarray
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sample_indices"] = self.sample_indices.tolist()
        d["score"] = float(self.score)
        return d


class ErrorModeDiscovery(ABC):
    """Interface every algorithm implements.

    Inputs (intentionally minimal — matches the assignment definition):
        * ``predictions``: per-sample prediction table from ``inference.py``
        * ``features``:    (N, D) feature matrix aligned with ``predictions`` row order

    Output:
        list of ``PredictedSlice`` objects, sorted by ``score`` descending.
    """

    name: str = "base"

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.num_slices: int = cfg.get("num_slices", 10)

    @abstractmethod
    def discover(
        self, predictions: pd.DataFrame, features: np.ndarray
    ) -> list[PredictedSlice]:
        ...

    def __call__(self, predictions: pd.DataFrame, features: np.ndarray) -> list[PredictedSlice]:
        slices = self.discover(predictions, features)
        return sorted(slices, key=lambda s: s.score, reverse=True)
