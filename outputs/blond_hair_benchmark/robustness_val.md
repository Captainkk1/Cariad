# Robustness Check

This sweep is benchmark-oriented: we test whether the qualitative conclusion is stable under nearby, reasonable hyperparameters.

| Setting Group   | Method       | Label                 | Overrides                            |   Recall@1 |   Recall@3 |   Recall@5 |   Mean Prec |   Err Conc |   DR @.25 |   Attr Lift |   # Parts |   Full Union Recall (diag) |
|:----------------|:-------------|:----------------------|:-------------------------------------|-----------:|-----------:|-----------:|------------:|-----------:|----------:|------------:|----------:|---------------------------:|
| loss_fraction   | loss_only    | loss_only_top=0.05    | loss_only.top_fraction=0.05          |      0.736 |      0.736 |      0.736 |       1.000 |     14.727 |     0.000 |       0.266 |         1 |                      0.736 |
| loss_fraction   | loss_cluster | loss_cluster_top=0.05 | loss_cluster.top_loss_fraction=0.05  |      0.059 |      0.228 |      0.374 |       1.000 |     14.727 |     0.000 |       0.381 |        10 |                      0.736 |
| loss_fraction   | loss_only    | loss_only_top=0.10    | loss_only.top_fraction=0.1           |      1.000 |      1.000 |      1.000 |       0.679 |     10.004 |     0.000 |       0.290 |         1 |                      1.000 |
| loss_fraction   | loss_cluster | loss_cluster_top=0.10 | loss_cluster.top_loss_fraction=0.1   |      0.087 |      0.305 |      0.495 |       0.684 |     10.068 |     0.000 |       0.379 |        10 |                      1.000 |
| loss_fraction   | loss_only    | loss_only_top=0.20    | loss_only.top_fraction=0.2           |      1.000 |      1.000 |      1.000 |       0.340 |      5.001 |     0.100 |       0.262 |         1 |                      1.000 |
| loss_fraction   | loss_cluster | loss_cluster_top=0.20 | loss_cluster.top_loss_fraction=0.2   |      0.108 |      0.307 |      0.489 |       0.342 |      5.039 |     0.000 |       0.347 |        10 |                      1.000 |
| num_slices      | loss_cluster | loss_cluster_k=5      | num_slices=5                         |      0.193 |      0.627 |      1.000 |       0.678 |      9.990 |     0.000 |       0.327 |         5 |                      1.000 |
| num_slices      | feature_gmm  | feature_gmm_k=5       | num_slices=5                         |      0.286 |      0.452 |      0.686 |       0.189 |      2.781 |     0.000 |       0.354 |         5 |                      0.686 |
| num_slices      | loss_cluster | loss_cluster_k=10     | num_slices=10                        |      0.087 |      0.305 |      0.495 |       0.684 |     10.068 |     0.000 |       0.379 |        10 |                      1.000 |
| num_slices      | feature_gmm  | feature_gmm_k=10      | num_slices=10                        |      0.286 |      0.452 |      0.686 |       0.109 |      1.602 |     0.300 |       0.392 |        10 |                      1.000 |
| gmm_components  | feature_gmm  | feature_gmm_comp=3    | feature_gmm.n_components_per_class=3 |      0.371 |      0.490 |      0.991 |       0.111 |      1.639 |     0.300 |       0.372 |         6 |                      1.000 |
| gmm_components  | feature_gmm  | feature_gmm_comp=5    | feature_gmm.n_components_per_class=5 |      0.286 |      0.452 |      0.686 |       0.109 |      1.602 |     0.300 |       0.392 |        10 |                      1.000 |

## Summary

- `gmm_components` sweep: Recall@3 ranges from 0.452 to 0.490; best Recall@3 = feature_gmm (feature_gmm_comp=3).
- `gmm_components` sweep: best Mean Prec = feature_gmm (feature_gmm_comp=3), best DR @.25 = feature_gmm (feature_gmm_comp=3).
- `loss_fraction` sweep: Recall@3 ranges from 0.228 to 1.000; best Recall@3 = loss_only (loss_only_top=0.10).
- `loss_fraction` sweep: best Mean Prec = loss_only (loss_only_top=0.05), best DR @.25 = loss_only (loss_only_top=0.20).
- `num_slices` sweep: Recall@3 ranges from 0.305 to 0.627; best Recall@3 = loss_cluster (loss_cluster_k=5).
- `num_slices` sweep: best Mean Prec = loss_cluster (loss_cluster_k=10), best DR @.25 = feature_gmm (feature_gmm_k=10).
- These sweeps are for benchmark robustness only; they are not presented as algorithm tuning.

## Notes

- Reported recall columns: Recall@1, Recall@3, Recall@5.
- `Full Union Recall (diag)` is diagnostic only and should not be treated as a headline metric.

