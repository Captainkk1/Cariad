# Benchmark for Evaluating Error Mode Discovery Algorithms

A prototype benchmark that quantifies how well *error mode discovery* algorithms
find systematic failure subgroups in a classifier trained on **CelebA**.

## Core idea

Train a frozen ResNet-18 on `Blond_Hair`.  The classifier inherits spurious
correlations (blond &harr; female), so it fails on certain subgroups.  Four
discovery algorithms of increasing complexity try to find those subgroups.  We
measure quality with 5 complementary metrics and compare via a unified table.

## Project structure

```
Cariad/
├── configs/
│   └── colab.yaml              # single config (Colab T4 or local GPU)
├── src/
│   ├── data.py                 # CelebA dataset wrapper (+ subset support)
│   ├── models.py               # Frozen ResNet-18 + 2-class head
│   ├── train.py                # Training loop
│   ├── inference.py            # Predictions + penultimate features
│   ├── evaluation.py           # Reference partitions + 5 metrics
│   ├── utils.py
│   └── discovery/
│       ├── base.py             # Abstract interface
│       ├── random_baseline.py  # Floor: random partition
│       ├── loss_only.py        # Top-loss threshold
│       ├── loss_cluster.py     # Top-loss + KMeans
│       └── feature_gmm.py     # GEORGE-style GMM (optional ceiling)
├── scripts/
│   ├── 01_train.py             # Train classifier + inference
│   ├── 02_discover.py          # Run a single discovery algorithm
│   ├── 03_evaluate.py          # Evaluate one algorithm in detail
│   └── 04_compare.py           # Run all algorithms, produce comparison table
├── tests/
│   └── test_smoke.py           # Synthetic-data end-to-end smoke test
├── notebooks/
│   ├── visualize.ipynb         # Local visualization
│   └── colab_pipeline.ipynb    # All-in-one Colab driver
└── docs/
    └── plan.md                 # Detailed project plan & analysis
```

## Quick start — Google Colab (recommended)

1. Upload `Cariad/` to Google Drive (`MyDrive/Cariad/`).
2. Put the three CelebA files in `MyDrive/Cariad/celeba_raw/`:
   - `img_align_celeba.zip` (Align&Cropped Images)
   - `list_attr_celeba.txt` (Attributes Annotations)
   - `list_eval_partition.txt` (Train/Val/Test Partitions)
3. Open `notebooks/colab_pipeline.ipynb` in Colab, select **T4 GPU**, **Run all**.
4. End-to-end takes ~6-8 min on free T4.

## Quick start — Local

```bash
pip install -r requirements.txt

# 1. Train + inference
python scripts/01_train.py --config configs/colab.yaml

# 2. Compare all 4 algorithms
python scripts/04_compare.py --config configs/colab.yaml

# 3. (Optional) Detailed report for one algorithm
python scripts/03_evaluate.py --config configs/colab.yaml --method loss_cluster
```

## Discovery algorithms (complexity ladder)

| Method | Description | Features? | Clustering? |
|:---|:---|:---:|:---:|
| `random` | Random partition (floor baseline) | No | No |
| `loss_only` | Top-20% loss samples as one group | No | No |
| `loss_cluster` | Top-loss + KMeans in feature space | Yes | KMeans |
| `feature_gmm` | Class-conditional GMM (GEORGE-style, optional) | Yes | GMM |

## Evaluation metrics (5-metric bundle)

| Metric | Measures | Ideal |
|:---|:---|:---:|
| **Precision** | Fraction of predicted partition that are errors | High |
| **Error Recall** | Fraction of all errors captured | High |
| **Error Concentration** | Slice error rate / overall error rate | >> 1 |
| **Discovery Rate** | Fraction of reference modes recovered (IoU >= threshold) | High |
| **Purity** | Attribute homogeneity of predicted partitions | High |

## Smoke test

```bash
pytest tests/test_smoke.py -v
```

Runs the full pipeline on synthetic data in < 10 seconds, no CelebA needed.

## References

- Eyuboglu et al., *Domino*, ICLR 2022
- d'Eon et al., *Spotlight*, FAccT 2022
- Sohoni et al., *GEORGE*, NeurIPS 2020
- Sagawa et al., *GroupDRO*, ICLR 2020
- Liu et al., *JTT*, ICML 2021

## License

Research prototype for CARIAD AI Performance Management interview assignment.
