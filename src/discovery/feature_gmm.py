"""Optional upper-bound baseline: GEORGE-style class-conditional GMM.

For each true-label class, fit a Gaussian Mixture Model on the penultimate
features and treat each component as a candidate subgroup.  Components are
ranked by within-component error rate.

This is the most complex algorithm in the benchmark ladder.  It is marked
*optional* — the core benchmark story works with Random / Loss-only /
Loss+KMeans alone.  Include it only if it runs cleanly and adds to the
results narrative.

Reference: Sohoni et al., "No Subclass Left Behind (GEORGE)", NeurIPS 2020.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from .base import ErrorModeDiscovery, PredictedSlice


class FeatureGMMDiscovery(ErrorModeDiscovery):
    name = "feature_gmm"

    def discover(
        self, predictions: pd.DataFrame, features: np.ndarray
    ) -> list[PredictedSlice]:
        params = self.cfg.get("feature_gmm", {})
        n_per_class = int(params.get("n_components_per_class", 5))
        pca_dim = int(params.get("feature_dim_reduce", 32))

        labels = predictions["label"].to_numpy()
        loss = predictions["loss"].to_numpy()
        sample_idx = predictions["sample_idx"].to_numpy()

        feats = features
        if feats.shape[1] > pca_dim:
            feats = PCA(n_components=pca_dim, random_state=0).fit_transform(feats)

        slices: list[PredictedSlice] = []
        for c in np.unique(labels):
            mask_c = labels == c
            x_c = feats[mask_c]
            idx_c = sample_idx[mask_c]
            loss_c = loss[mask_c]
            k = min(n_per_class, max(1, len(x_c) // 50))
            if k < 1 or len(x_c) < k:
                continue
            gmm = GaussianMixture(
                n_components=k, random_state=0, covariance_type="diag"
            )
            comp = gmm.fit_predict(x_c)
            for j in range(k):
                m = comp == j
                if m.sum() < 5:
                    continue
                slices.append(
                    PredictedSlice(
                        sample_indices=idx_c[m],
                        score=float(loss_c[m].mean()),
                        metadata={
                            "method": self.name,
                            "class": int(c),
                            "component": int(j),
                            "size": int(m.sum()),
                        },
                    )
                )

        slices.sort(key=lambda s: s.score, reverse=True)
        return slices[: self.num_slices]
