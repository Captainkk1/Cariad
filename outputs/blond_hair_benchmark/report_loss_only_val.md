# Error Mode Discovery Report -- loss_only (val)

* Target attribute: **Blond_Hair**
* Overall classifier error rate: **0.0679**
* Reference partitions: 10, Predicted: 1
* Reference definition: **full attribute-defined subgroup**

## Headline metrics

| Metric | Value |
|:---|---:|
| Mean precision | 0.679 |
| Union precision | 0.679 |
| Recall@1 slices | 1.000 |
| Recall@3 slices | 1.000 |
| Recall@5 slices | 1.000 |
| Full union error recall (`diagnostic only`) | 1.000 |
| Best slice error recall | 1.000 |
| Mean Error Concentration | 10.00x |
| Discovery Rate (IoU>=0.25) | 0.000 |
| Discovery Rate (IoU>=0.50) | 0.000 |
| Mean attribute lift | 0.290 |

## Metric interpretation

| Metric | Measures | Tends to favor | Limitation |
|:---|:---|:---|:---|
| Mean precision | Are discovered slices mostly errors? | small, high-purity slices | can ignore coverage |
| Union precision | Is the reviewed pool error-dense overall? | concentrated review sets | can hide internal slice quality differences |
| Recall@K slices | How many errors are found if a human inspects only top-K slices? | early triage usefulness | depends on slice ranking and chosen K |
| Discovery rate | Do predicted slices overlap attribute-defined reference groups? | broad subgroup recovery | depends on oracle subgroup granularity and IoU threshold |
| Attribute lift | Are slices human-interpretable via attribute enrichment? | semantically coherent slices | high lift does not guarantee high error density |
| Full union error recall | What happens if every slice is merged? | methods that cover most samples | often saturates; use only as diagnostic |

## Cumulative recall-by-rank

![Cumulative recall by rank](cumulative_recall_loss_only_val.png)

| top-N slices | cumulative recall |
|---:|---:|
| 1 | 1.000 |

## Predicted partitions (by algorithm score)
| rank | size | score | prec | recall | err_conc | attr_lift | top attr | best ref | group IoU | error IoU |
|---:|---:|---:|---:|---:|---:|---:|:---|:---|---:|---:|
| 0 | 1986 | 1.172 | 0.679 | 1.000 | 10.00x | 0.290 | Male=0 | Male=0 | 0.147 | 0.582 |

## Predicted partition interpretations

### slice 0 (size=1986, prec=0.679, err_conc=10.00x)
- Male=0 | partition share=0.864, population share=0.574, lift=0.290
- Black_Hair=0 | partition share=0.997, population share=0.791, lift=0.206
- Wearing_Lipstick=1 | partition share=0.642, population share=0.446, lift=0.196

## Reference partitions (worst-error first)
| attribute | val | group size | n_errors | err_rate | err_lift | best group IoU | best error IoU | matched pred |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pale_Skin | 1 | 856 | 98 | 0.114 | 1.69x | 0.052 | 0.049 | 0 |
| Male | 0 | 11409 | 1155 | 0.101 | 1.49x | 0.147 | 0.582 | 0 |
| Rosy_Cheeks | 1 | 1358 | 137 | 0.101 | 1.49x | 0.064 | 0.069 | 0 |
| Wearing_Necklace | 1 | 2396 | 236 | 0.098 | 1.45x | 0.089 | 0.119 | 0 |
| Wearing_Lipstick | 1 | 8860 | 867 | 0.098 | 1.44x | 0.133 | 0.437 | 0 |
| Wearing_Earrings | 1 | 3789 | 368 | 0.097 | 1.43x | 0.104 | 0.185 | 0 |
| Heavy_Makeup | 1 | 7751 | 749 | 0.097 | 1.42x | 0.127 | 0.377 | 0 |
| Blurry | 1 | 940 | 89 | 0.095 | 1.39x | 0.041 | 0.045 | 0 |
| Wavy_Hair | 1 | 5495 | 520 | 0.095 | 1.39x | 0.116 | 0.262 | 0 |
| Bangs | 1 | 2915 | 267 | 0.092 | 1.35x | 0.088 | 0.134 | 0 |
