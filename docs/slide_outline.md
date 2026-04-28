# Slide Outline: Error Mode Discovery Benchmark

## Slide 1. Title

- Title: Evaluation of an Error Mode Discovery Algorithm for a Trained Classifier
- Subtitle: CelebA benchmark for systematic failure discovery
- One-line claim: the work focuses on benchmark design, not on inventing a new model

## Slide 2. Problem and assignment framing

- Define `error mode`: a systematic, human-understandable failure subgroup
- State the assignment constraint:
  discovery cannot use CelebA fine-grained attributes
- State the real question:
  how do we measure whether a discovery algorithm found useful error modes?

## Slide 3. Dataset and classifier setup

- Dataset: CelebA
- Target task: `Blond_Hair`
- Model: frozen pretrained ResNet-18 + linear head
- Why this setup works:
  the model is intentionally simple but exhibits systematic subgroup failures

## Slide 4. Discovery algorithms

- `random`: floor sanity check
- `loss_only`: simplest non-trivial baseline
- `loss_cluster`: high-loss samples + clustering
- `feature_gmm`: class-conditional GMM baseline
- Key message:
  the ladder tests whether the benchmark can distinguish weak vs stronger methods

## Slide 5. Benchmark design

- Reference partition:
  full attribute-defined subgroup, not error-only subset
- Evaluation-stage oracle:
  CelebA held-out attributes are used only after discovery
- Why this matters:
  it aligns better with the definition of “underperforming subgroup”

## Slide 6. Metrics

- Mean precision
- Union precision
- Recall@1 / Recall@3 / Recall@5 slices
- Mean error concentration
- Discovery rate at IoU 0.25 / 0.50
- Mean attribute lift
- Diagnostic only:
  best-slice recall and full-union recall

## Slide 7. Main quantitative results

- Insert comparison table from `comparison_<split>.md`
- Highlight best method per metric
- State the trade-off clearly:
  high recall does not imply good mode separation

## Slide 8. Qualitative error modes

- Pick 2-3 predicted slices from the strongest method(s)
- For each slice show:
  size, precision, error concentration, best matching reference group
- Show top attributes:
  partition share vs population share
- Optional:
  add a small image grid

## Slide 9. Limitations

- Single dataset / single target task
- Attribute-based oracle is still an approximation
- Discovery quality depends on the trained classifier's failure profile
- Complex methods may not win on every metric

## Slide 10. Robustness

- Small one-factor-at-a-time sweep:
  top loss budget, num_slices, GMM components
- Goal:
  show benchmark conclusions are stable under nearby reasonable settings

## Slide 11. Conclusion

- Benchmark is the main contribution
- Multi-metric evaluation is necessary
- The benchmark exposes the difference between finding hard examples and finding error modes

## Slide 12. Backup / Q&A

- Why full-group reference instead of error-only reference?
- Why Recall@K slices instead of full-union recall?
- Why exclude the target attribute from interpretability metrics?
- If `loss_only` wins recall, why do we still need clustering methods?
