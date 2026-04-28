# Error Mode Discovery Report -- random (val)

* Target attribute: **Blond_Hair**
* Overall classifier error rate: **0.0679**
* Reference partitions: 10, Predicted: 10
* Reference definition: **full attribute-defined subgroup**

## Headline metrics

| Metric | Value |
|:---|---:|
| Mean precision | 0.068 |
| Union precision | 0.068 |
| Recall@1 slices | 0.112 |
| Recall@3 slices | 0.325 |
| Recall@5 slices | 0.526 |
| Full union error recall (`diagnostic only`) | 1.000 |
| Best slice error recall | 0.114 |
| Mean Error Concentration | 1.00x |
| Discovery Rate (IoU>=0.25) | 0.000 |
| Discovery Rate (IoU>=0.50) | 0.000 |
| Mean attribute lift | 0.020 |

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

![Cumulative recall by rank](cumulative_recall_random_val.png)

| top-N slices | cumulative recall |
|---:|---:|
| 1 | 0.112 |
| 2 | 0.226 |
| 3 | 0.325 |
| 4 | 0.426 |
| 5 | 0.526 |
| 6 | 0.627 |
| 7 | 0.722 |
| 8 | 0.812 |
| 9 | 0.907 |
| 10 | 1.000 |

## Predicted partitions (by algorithm score)
| rank | size | score | prec | recall | err_conc | attr_lift | top attr | best ref | group IoU | error IoU |
|---:|---:|---:|---:|---:|---:|---:|:---|:---|---:|---:|
| 0 | 1975 | 0.180 | 0.076 | 0.112 | 1.13x | 0.017 | Wavy_Hair=1 | Male=0 | 0.090 | 0.043 |
| 1 | 2010 | 0.179 | 0.077 | 0.114 | 1.13x | 0.019 | Wavy_Hair=0 | Male=0 | 0.092 | 0.042 |
| 2 | 1994 | 0.172 | 0.067 | 0.099 | 0.98x | 0.022 | Oval_Face=1 | Male=0 | 0.093 | 0.038 |
| 3 | 1960 | 0.171 | 0.069 | 0.101 | 1.02x | 0.016 | Mouth_Slightly_Open=0 | Male=0 | 0.094 | 0.036 |
| 4 | 1929 | 0.170 | 0.071 | 0.101 | 1.04x | 0.023 | Wearing_Lipstick=1 | Male=0 | 0.093 | 0.038 |
| 5 | 2045 | 0.169 | 0.067 | 0.101 | 0.98x | 0.018 | Eyeglasses=0 | Male=0 | 0.097 | 0.038 |
| 6 | 2047 | 0.163 | 0.063 | 0.095 | 0.92x | 0.024 | Brown_Hair=1 | Male=0 | 0.094 | 0.038 |
| 7 | 2000 | 0.162 | 0.061 | 0.090 | 0.90x | 0.027 | Wavy_Hair=1 | Male=0 | 0.095 | 0.035 |
| 8 | 1967 | 0.157 | 0.065 | 0.094 | 0.95x | 0.011 | High_Cheekbones=0 | Male=0 | 0.094 | 0.036 |
| 9 | 1940 | 0.154 | 0.065 | 0.093 | 0.96x | 0.023 | Oval_Face=0 | Male=0 | 0.088 | 0.039 |

## Predicted partition interpretations

### slice 0 (size=1975, prec=0.076, err_conc=1.13x)
- Wavy_Hair=1 | partition share=0.294, population share=0.277, lift=0.017
- Male=1 | partition share=0.439, population share=0.426, lift=0.013
- Big_Nose=0 | partition share=0.764, population share=0.751, lift=0.013

### slice 1 (size=2010, prec=0.077, err_conc=1.13x)
- Wavy_Hair=0 | partition share=0.743, population share=0.723, lift=0.019
- Heavy_Makeup=0 | partition share=0.627, population share=0.610, lift=0.017
- Straight_Hair=1 | partition share=0.221, population share=0.206, lift=0.015

### slice 2 (size=1994, prec=0.067, err_conc=0.98x)
- Oval_Face=1 | partition share=0.302, population share=0.280, lift=0.022
- Black_Hair=1 | partition share=0.224, population share=0.209, lift=0.016
- Bags_Under_Eyes=0 | partition share=0.807, population share=0.793, lift=0.015

### slice 3 (size=1960, prec=0.069, err_conc=1.02x)
- Mouth_Slightly_Open=0 | partition share=0.534, population share=0.518, lift=0.016
- Attractive=1 | partition share=0.535, population share=0.520, lift=0.015
- Wavy_Hair=0 | partition share=0.737, population share=0.723, lift=0.014

### slice 4 (size=1929, prec=0.071, err_conc=1.04x)
- Wearing_Lipstick=1 | partition share=0.469, population share=0.446, lift=0.023
- Wearing_Necklace=1 | partition share=0.142, population share=0.121, lift=0.021
- Pointy_Nose=1 | partition share=0.305, population share=0.285, lift=0.020

## Reference partitions (worst-error first)
| attribute | val | group size | n_errors | err_rate | err_lift | best group IoU | best error IoU | matched pred |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pale_Skin | 1 | 856 | 98 | 0.114 | 1.69x | 0.034 | 0.007 | 1 |
| Male | 0 | 11409 | 1155 | 0.101 | 1.49x | 0.097 | 0.043 | 5 |
| Rosy_Cheeks | 1 | 1358 | 137 | 0.101 | 1.49x | 0.045 | 0.011 | 4 |
| Wearing_Necklace | 1 | 2396 | 236 | 0.098 | 1.45x | 0.068 | 0.014 | 4 |
| Wearing_Lipstick | 1 | 8860 | 867 | 0.098 | 1.44x | 0.092 | 0.035 | 7 |
| Wearing_Earrings | 1 | 3789 | 368 | 0.097 | 1.43x | 0.079 | 0.021 | 5 |
| Heavy_Makeup | 1 | 7751 | 749 | 0.097 | 1.42x | 0.089 | 0.032 | 7 |
| Blurry | 1 | 940 | 89 | 0.095 | 1.39x | 0.040 | 0.009 | 0 |
| Wavy_Hair | 1 | 5495 | 520 | 0.095 | 1.39x | 0.088 | 0.028 | 7 |
| Bangs | 1 | 2915 | 267 | 0.092 | 1.35x | 0.067 | 0.016 | 6 |
