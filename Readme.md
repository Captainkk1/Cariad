# Benchmark for Evaluating Error Mode Discovery Algorithms

A prototype benchmark that quantifies how well *error mode discovery* algorithms
find systematic failure subgroups in a classifier trained on **CelebA**.

## Core idea

Train a frozen ResNet-18 on `Blond_Hair`.  The classifier inherits spurious
correlations (blond &harr; female), so it fails on certain subgroups.  Four
discovery algorithms of increasing complexity try to find those subgroups.  We
measure quality with 5 complementary metrics and compare via a unified table.

Discovery uses only **training labels** plus **outputs of the trained classifier**
(loss, probabilities, and penultimate-layer embeddings).  The latter are
deterministic functions of `(image, classifier)` and satisfy the assignment’s
input intent; fine-grained CelebA attributes are **not** fed into discovery.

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

# 4. Generate a submission-style markdown summary from the latest run
python scripts/05_generate_assignment_md.py --config configs/colab.yaml

# 5. (Recommended) Run a small robustness sweep for the benchmark conclusion
python scripts/06_robustness_check.py --config configs/colab.yaml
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
| **Mean Precision** | Average error fraction across predicted partitions | High |
| **Union Precision** | Error fraction of the union of all predicted partitions | High |
| **Recall@1 / @3 / @5 slices** | Fraction of all errors captured by the top-K highest-scoring predicted partitions | High |
| **Error Concentration** | Slice error rate / overall error rate | >> 1 |
| **Discovery Rate** | Fraction of reference modes recovered (IoU >= threshold) | High |
| **Attribute lift** | Strongest per-attribute enrichment above population baseline | High |

`Full union error recall` is still exported, but it is treated as **diagnostic only** because it often saturates when many slices cover most samples.

## Smoke test

```bash
pytest tests/test_smoke.py -v
```

Runs the full pipeline on synthetic data in < 10 seconds, no CelebA needed.

## Freeing file-count quota (NFS inode limit)

If ``git`` or other tools report ``Disk quota exceeded`` because of a **file count** cap, you can remove **train** images that your config’s ``train_subset_size`` never uses. **Val and test images stay.** The selection matches ``build_dataloaders`` (RNG seed 0). From the repo root, with ``configs/server.yaml`` pointing at your ``celeba_raw``:

```bash
# Inspect (no deletions)
python -m src.data --prune-unused-train --dry-run

# Apply (deletes only excluded train-split files)
python -m src.data --prune-unused-train --yes

# Re-check loaders load one batch each
python -m src.data --prune-unused-train --verify-only
```

Changing ``train_subset_size`` or adding ``val_subset_size`` / ``test_subset_size`` changes which files are required; **re-run only after updating the YAML** so the keep-set matches. If you prune, then change subset sizes, restore images from a backup or re-unpack CelebA.

## References

- Eyuboglu et al., *Domino*, ICLR 2022
- d'Eon et al., *Spotlight*, FAccT 2022
- Sohoni et al., *GEORGE*, NeurIPS 2020
- Sagawa et al., *GroupDRO*, ICLR 2020
- Liu et al., *JTT*, ICML 2021

## License

Research prototype for CARIAD AI Performance Management interview assignment.
