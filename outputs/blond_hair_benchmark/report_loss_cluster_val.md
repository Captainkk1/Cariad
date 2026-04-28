# Error Mode Discovery Report -- loss_cluster (val)

* Target attribute: **Blond_Hair**
* Overall classifier error rate: **0.0679**
* Reference partitions: 10, Predicted: 10
* Reference definition: **full attribute-defined subgroup**

## Headline metrics

| Metric | Value |
|:---|---:|
| Mean precision | 0.684 |
| Union precision | 0.679 |
| Recall@1 slices | 0.087 |
| Recall@3 slices | 0.305 |
| Recall@5 slices | 0.495 |
| Full union error recall (`diagnostic only`) | 1.000 |
| Best slice error recall | 0.128 |
| Mean Error Concentration | 10.07x |
| Discovery Rate (IoU>=0.25) | 0.000 |
| Discovery Rate (IoU>=0.50) | 0.000 |
| Mean attribute lift | 0.379 |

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

![Cumulative recall by rank](cumulative_recall_loss_cluster_val.png)

| top-N slices | cumulative recall |
|---:|---:|
| 1 | 0.087 |
| 2 | 0.189 |
| 3 | 0.305 |
| 4 | 0.413 |
| 5 | 0.495 |
| 6 | 0.566 |
| 7 | 0.675 |
| 8 | 0.797 |
| 9 | 0.925 |
| 10 | 1.000 |

## Predicted partitions (by algorithm score)
| rank | size | score | prec | recall | err_conc | attr_lift | top attr | best ref | group IoU | error IoU |
|---:|---:|---:|---:|---:|---:|---:|:---|:---|---:|---:|
| 0 | 163 | 1.387 | 0.724 | 0.087 | 10.66x | 0.336 | Wearing_Lipstick=0 | Blurry=1 | 0.008 | 0.035 |
| 1 | 186 | 1.287 | 0.737 | 0.102 | 10.85x | 0.275 | Male=0 | Blurry=1 | 0.029 | 0.119 |
| 2 | 213 | 1.271 | 0.732 | 0.116 | 10.79x | 0.446 | Wavy_Hair=1 | Wavy_Hair=1 | 0.028 | 0.188 |
| 3 | 209 | 1.234 | 0.699 | 0.108 | 10.29x | 0.199 | Black_Hair=0 | Wearing_Earrings=1 | 0.017 | 0.091 |
| 4 | 165 | 1.191 | 0.673 | 0.082 | 9.91x | 0.250 | Male=0 | Blurry=1 | 0.036 | 0.124 |
| 5 | 130 | 1.147 | 0.731 | 0.070 | 10.76x | 0.608 | Young=0 | Wearing_Necklace=1 | 0.017 | 0.096 |
| 6 | 225 | 1.092 | 0.653 | 0.109 | 9.62x | 0.364 | Male=0 | Bangs=1 | 0.023 | 0.110 |
| 7 | 266 | 1.083 | 0.620 | 0.122 | 9.14x | 0.437 | Wearing_Lipstick=1 | Rosy_Cheeks=1 | 0.042 | 0.152 |
| 8 | 264 | 1.068 | 0.655 | 0.128 | 9.65x | 0.373 | Male=0 | Bangs=1 | 0.029 | 0.141 |
| 9 | 165 | 1.047 | 0.612 | 0.075 | 9.01x | 0.499 | Wavy_Hair=1 | Wavy_Hair=1 | 0.023 | 0.123 |

## Predicted partition interpretations

### slice 0 (size=163, prec=0.724, err_conc=10.66x)
- Wearing_Lipstick=0 | partition share=0.890, population share=0.554, lift=0.336
- Heavy_Makeup=0 | partition share=0.902, population share=0.610, lift=0.292
- Attractive=0 | partition share=0.718, population share=0.480, lift=0.238

### slice 1 (size=186, prec=0.737, err_conc=10.85x)
- Male=0 | partition share=0.849, population share=0.574, lift=0.275
- Black_Hair=0 | partition share=1.000, population share=0.791, lift=0.209
- Bangs=1 | partition share=0.344, population share=0.147, lift=0.197

### slice 2 (size=213, prec=0.732, err_conc=10.79x)
- Wavy_Hair=1 | partition share=0.723, population share=0.277, lift=0.446
- Wearing_Lipstick=1 | partition share=0.878, population share=0.446, lift=0.432
- Male=0 | partition share=1.000, population share=0.574, lift=0.426

### slice 3 (size=209, prec=0.699, err_conc=10.29x)
- Black_Hair=0 | partition share=0.990, population share=0.791, lift=0.199
- Male=0 | partition share=0.770, population share=0.574, lift=0.196
- Oval_Face=1 | partition share=0.464, population share=0.280, lift=0.184

### slice 4 (size=165, prec=0.673, err_conc=9.91x)
- Male=0 | partition share=0.824, population share=0.574, lift=0.250
- Black_Hair=0 | partition share=0.994, population share=0.791, lift=0.203
- Blurry=1 | partition share=0.230, population share=0.047, lift=0.183

## Reference partitions (worst-error first)
| attribute | val | group size | n_errors | err_rate | err_lift | best group IoU | best error IoU | matched pred |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pale_Skin | 1 | 856 | 98 | 0.114 | 1.69x | 0.029 | 0.078 | 4 |
| Male | 0 | 11409 | 1155 | 0.101 | 1.49x | 0.023 | 0.131 | 7 |
| Rosy_Cheeks | 1 | 1358 | 137 | 0.101 | 1.49x | 0.042 | 0.110 | 7 |
| Wearing_Necklace | 1 | 2396 | 236 | 0.098 | 1.45x | 0.026 | 0.096 | 7 |
| Wearing_Lipstick | 1 | 8860 | 867 | 0.098 | 1.44x | 0.026 | 0.151 | 7 |
| Wearing_Earrings | 1 | 3789 | 368 | 0.097 | 1.43x | 0.024 | 0.109 | 8 |
| Heavy_Makeup | 1 | 7751 | 749 | 0.097 | 1.42x | 0.027 | 0.152 | 7 |
| Blurry | 1 | 940 | 89 | 0.095 | 1.39x | 0.036 | 0.124 | 4 |
| Wavy_Hair | 1 | 5495 | 520 | 0.095 | 1.39x | 0.028 | 0.188 | 2 |
| Bangs | 1 | 2915 | 267 | 0.092 | 1.35x | 0.029 | 0.127 | 8 |
