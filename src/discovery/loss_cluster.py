"""Baseline #1: Top-loss + KMeans on (PCA-reduced) features.

Pipeline
--------
1. Take the top ``top_loss_fraction`` highest-loss samples.
2. Reduce their features with PCA to ``feature_dim_reduce`` dims.
3. KMeans cluster into ``num_slices`` groups.
4. Each cluster = a PredictedSlice; score = mean loss of cluster.

Why this is a good Baseline
---------------------------
* Trivially simple, no tuning beyond ``num_slices``.
* Already exploits two natural signals: high loss + feature similarity.
* Beating it cleanly is non-trivial — exactly what we want to demonstrate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from .base import ErrorModeDiscovery, PredictedSlice


class LossClusterDiscovery(ErrorModeDiscovery):
    name = "loss_cluster"

    def discover(
        self, predictions: pd.DataFrame, features: np.ndarray
    ) -> list[PredictedSlice]:
        params = self.cfg.get("loss_cluster", {})
        top_frac = float(params.get("top_loss_fraction", 0.2))
        pca_dim = int(params.get("feature_dim_reduce", 32))

        loss = predictions["loss"].to_numpy()
        sample_idx = predictions["sample_idx"].to_numpy()

        n_select = max(self.num_slices * 5, int(len(loss) * top_frac))
        n_select = min(n_select, len(loss))
        topk = np.argpartition(-loss, n_select - 1)[:n_select]
        sel_feats = features[topk]
        sel_loss = loss[topk]
        sel_idx = sample_idx[topk]

        # PCA only if D > target
        if sel_feats.shape[1] > pca_dim:
            pca = PCA(n_components=pca_dim, random_state=0)
            sel_feats = pca.fit_transform(sel_feats)

        n_clusters = min(self.num_slices, len(sel_idx))
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=0)
        cluster_ids = km.fit_predict(sel_feats)

        slices: list[PredictedSlice] = []
        for c in range(n_clusters):
            mask = cluster_ids == c
            if mask.sum() == 0:
                continue
            slices.append(
                PredictedSlice(
                    sample_indices=sel_idx[mask],
                    score=float(sel_loss[mask].mean()),
                    metadata={
                        "method": self.name,
                        "cluster_id": int(c),
                        "size": int(mask.sum()),
                    },
                )
            )
        return slices
