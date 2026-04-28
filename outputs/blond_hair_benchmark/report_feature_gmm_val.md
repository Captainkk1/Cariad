# Error Mode Discovery Report -- feature_gmm (val)

* Target attribute: **Blond_Hair**
* Overall classifier error rate: **0.0679**
* Reference partitions: 10, Predicted: 10
* Reference definition: **full attribute-defined subgroup**

## Headline metrics

| Metric | Value |
|:---|---:|
| Mean precision | 0.109 |
| Union precision | 0.068 |
| Recall@1 slices | 0.286 |
| Recall@3 slices | 0.452 |
| Recall@5 slices | 0.686 |
| Full union error recall (`diagnostic only`) | 1.000 |
| Best slice error recall | 0.286 |
| Mean Error Concentration | 1.60x |
| Discovery Rate (IoU>=0.25) | 0.300 |
| Discovery Rate (IoU>=0.50) | 0.000 |
| Mean attribute lift | 0.392 |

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

![Cumulative recall by rank](cumulative_recall_feature_gmm_val.png)

| top-N slices | cumulative recall |
|---:|---:|
| 1 | 0.286 |
| 2 | 0.385 |
| 3 | 0.452 |
| 4 | 0.664 |
| 5 | 0.686 |
| 6 | 0.872 |
| 7 | 0.888 |
| 8 | 0.999 |
| 9 | 0.999 |
| 10 | 1.000 |

## Predicted partitions (by algorithm score)
| rank | size | score | prec | recall | err_conc | attr_lift | top attr | best ref | group IoU | error IoU |
|---:|---:|---:|---:|---:|---:|---:|:---|:---|---:|---:|
| 0 | 1075 | 0.744 | 0.359 | 0.286 | 5.29x | 0.294 | Male=0 | Male=0 | 0.081 | 0.141 |
| 1 | 534 | 0.534 | 0.249 | 0.099 | 3.67x | 0.397 | Wearing_Lipstick=1 | Bangs=1 | 0.071 | 0.074 |
| 2 | 443 | 0.435 | 0.205 | 0.067 | 3.03x | 0.419 | Male=0 | Rosy_Cheeks=1 | 0.063 | 0.060 |
| 3 | 3675 | 0.178 | 0.078 | 0.212 | 1.15x | 0.173 | Male=0 | Male=0 | 0.223 | 0.058 |
| 4 | 568 | 0.177 | 0.053 | 0.022 | 0.78x | 0.489 | Wavy_Hair=1 | Wavy_Hair=1 | 0.077 | 0.018 |
| 5 | 3946 | 0.158 | 0.064 | 0.186 | 0.94x | 0.383 | Wearing_Lipstick=1 | Wearing_Lipstick=1 | 0.343 | 0.052 |
| 6 | 436 | 0.156 | 0.048 | 0.016 | 0.71x | 0.485 | Wearing_Lipstick=1 | Rosy_Cheeks=1 | 0.063 | 0.015 |
| 7 | 4829 | 0.106 | 0.031 | 0.110 | 0.45x | 0.246 | Wearing_Lipstick=0 | Male=0 | 0.126 | 0.019 |
| 8 | 1614 | 0.025 | 0.000 | 0.000 | 0.00x | 0.519 | Male=1 | Blurry=1 | 0.026 | 0.000 |
| 9 | 2747 | 0.021 | 0.001 | 0.001 | 0.01x | 0.519 | Male=1 | Wavy_Hair=1 | 0.027 | 0.000 |

## Predicted partition interpretations

### slice 0 (size=1075, prec=0.359, err_conc=5.29x)
- Male=0 | partition share=0.868, population share=0.574, lift=0.294
- Black_Hair=0 | partition share=0.999, population share=0.791, lift=0.208
- Brown_Hair=0 | partition share=0.948, population share=0.759, lift=0.189

### slice 1 (size=534, prec=0.249, err_conc=3.67x)
- Wearing_Lipstick=1 | partition share=0.843, population share=0.446, lift=0.397
- Heavy_Makeup=1 | partition share=0.758, population share=0.390, lift=0.368
- Male=0 | partition share=0.938, population share=0.574, lift=0.364

### slice 2 (size=443, prec=0.205, err_conc=3.03x)
- Male=0 | partition share=0.993, population share=0.574, lift=0.419
- Wearing_Lipstick=1 | partition share=0.851, population share=0.446, lift=0.405
- Heavy_Makeup=1 | partition share=0.731, population share=0.390, lift=0.341

### slice 3 (size=3675, prec=0.078, err_conc=1.15x)
- Male=0 | partition share=0.747, population share=0.574, lift=0.173
- Bangs=1 | partition share=0.275, population share=0.147, lift=0.128
- Wearing_Lipstick=1 | partition share=0.568, population share=0.446, lift=0.122

### slice 4 (size=568, prec=0.053, err_conc=0.78x)
- Wavy_Hair=1 | partition share=0.766, population share=0.277, lift=0.489
- Wearing_Lipstick=1 | partition share=0.891, population share=0.446, lift=0.445
- Male=0 | partition share=0.995, population share=0.574, lift=0.420

## Reference partitions (worst-error first)
| attribute | val | group size | n_errors | err_rate | err_lift | best group IoU | best error IoU | matched pred |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pale_Skin | 1 | 856 | 98 | 0.114 | 1.69x | 0.075 | 0.045 | 0 |
| Male | 0 | 11409 | 1155 | 0.101 | 1.49x | 0.321 | 0.141 | 5 |
| Rosy_Cheeks | 1 | 1358 | 137 | 0.101 | 1.49x | 0.100 | 0.030 | 5 |
| Wearing_Necklace | 1 | 2396 | 236 | 0.098 | 1.45x | 0.126 | 0.043 | 5 |
| Wearing_Lipstick | 1 | 8860 | 867 | 0.098 | 1.44x | 0.343 | 0.097 | 5 |
| Wearing_Earrings | 1 | 3789 | 368 | 0.097 | 1.43x | 0.186 | 0.067 | 5 |
| Heavy_Makeup | 1 | 7751 | 749 | 0.097 | 1.42x | 0.340 | 0.089 | 5 |
| Blurry | 1 | 940 | 89 | 0.095 | 1.39x | 0.091 | 0.051 | 7 |
| Wavy_Hair | 1 | 5495 | 520 | 0.095 | 1.39x | 0.224 | 0.073 | 5 |
| Bangs | 1 | 2915 | 267 | 0.092 | 1.35x | 0.181 | 0.055 | 3 |
