"""Error mode discovery algorithms — a controlled complexity ladder.

    Random (floor)  →  Loss-only (simplest)  →  Loss+KMeans (structured)
                                              →  Feature GMM (optional ceiling)
"""
from .base import ErrorModeDiscovery, PredictedSlice
from .feature_gmm import FeatureGMMDiscovery
from .loss_cluster import LossClusterDiscovery
from .loss_only import LossOnlyDiscovery
from .random_baseline import RandomDiscovery

ALGORITHMS: dict[str, type[ErrorModeDiscovery]] = {
    "random": RandomDiscovery,
    "loss_only": LossOnlyDiscovery,
    "loss_cluster": LossClusterDiscovery,
    "feature_gmm": FeatureGMMDiscovery,
}

CORE_METHODS = ["random", "loss_only", "loss_cluster"]
ALL_METHODS = CORE_METHODS + ["feature_gmm"]


def build(method: str, cfg_discovery: dict) -> ErrorModeDiscovery:
    if method not in ALGORITHMS:
        raise ValueError(
            f"Unknown discovery method {method!r}. Available: {list(ALGORITHMS)}"
        )
    return ALGORITHMS[method](cfg_discovery)


__all__ = [
    "ALGORITHMS",
    "ALL_METHODS",
    "CORE_METHODS",
    "ErrorModeDiscovery",
    "FeatureGMMDiscovery",
    "LossClusterDiscovery",
    "LossOnlyDiscovery",
    "PredictedSlice",
    "RandomDiscovery",
    "build",
]
