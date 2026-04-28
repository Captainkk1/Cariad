# Assignment Update: blond_hair_benchmark (val)

## 1. 核心任务理解

- 这份作业的重点是 benchmark design，不是发明一个更强的 discovery algorithm。
- discovery 阶段不能使用 CelebA 细粒度属性；evaluation 阶段才允许用属性来定义 reference subgroups。
- benchmark 需要区分三类能力：找错样本、拆分 distinct modes、给出可解释的错误群体。

## 2. 当前实验设置

- 数据集：CelebA，目标任务：`Blond_Hair` 二分类。
- classifier：frozen pretrained ResNet-18 + linear head。
- discovery ladder：`random` -> `loss_only` -> `loss_cluster` -> `feature_gmm`。
- 当前 split：`val`，整体 error rate = **0.0679**。
- 输出目录：`outputs/blond_hair_benchmark`。

## 3. Related Work 与本 benchmark 的改动

- `GroupDRO` / `JTT`：默认 subgroup 已知，重点是训练时的鲁棒优化，不直接解决未知 error mode discovery。
- `GEORGE` / `Domino` / `Spotlight`：关注自动发现 failure slices，但不同论文的 evaluation 口径并不统一。
- 本 benchmark 的改动有三点：
  1. reference mode 用完整 attribute subgroup，而不是 error-only subset。
  2. 用 multi-metric bundle 同时评估 concentration、budgeted recall、subgroup overlap 和 interpretability。
  3. 把 `full union recall` 降为 diagnostic only，避免它因为覆盖全集而失效。

## 4. Metric interpretation

| Metric | 测什么 | 更偏好什么行为 | 局限性 |
|:---|:---|:---|:---|
| Mean Prec | 单个 slice 是否错误密度高 | 小而纯的 error pocket | 不保证覆盖率 |
| Union Prec | 合并后的 review pool 是否高错误密度 | 集中式 error review | 会掩盖 slice 内部差异 |
| Recall@1 | 固定 review budget 下能覆盖多少错误 | 排名前几的 slice 很有用的方法 | 依赖 slice ranking 和 K 的选择 |
| Recall@3 | 固定 review budget 下能覆盖多少错误 | 排名前几的 slice 很有用的方法 | 依赖 slice ranking 和 K 的选择 |
| Recall@5 | 固定 review budget 下能覆盖多少错误 | 排名前几的 slice 很有用的方法 | 依赖 slice ranking 和 K 的选择 |
| Best Slice Recall | 单个最强 slice 能覆盖多少错误 | 一个大 hard-example bucket | 不能证明发现了多个 mode |
| Err Conc | slice 的错误率相对总体放大了多少 | 尖锐的 failure pocket | 会偏好很小的纯 slice |
| DR @.25 / DR @.50 | 是否与 attribute-defined reference group 重叠 | 粗粒度 subgroup recovery | 依赖 oracle subgroup 的粒度和 IoU 阈值 |
| Attr Lift | slice 是否有人类可解释的属性富集 | 语义一致的 slice | 不保证错误密度高 |
| Full union recall | 把所有 slice 全并起来还能覆盖多少错误 | 覆盖大范围样本的方法 | **diagnostic only**，容易饱和 |

## 5. Main results

| Method       |   Mean Prec |   Union Prec |   Best Slice Recall |   Err Conc |   DR @.25 |   DR @.50 |   Attr Lift |   # Parts |   Recall@1 |   Recall@3 |   Recall@5 |
|:-------------|------------:|-------------:|--------------------:|-----------:|----------:|----------:|------------:|----------:|-----------:|-----------:|-----------:|
| random       |       0.068 |        0.068 |               0.114 |      1.000 |     0.000 |     0.000 |       0.020 |        10 |      0.112 |      0.325 |      0.526 |
| loss_only    |       0.679 |        0.679 |               1.000 |     10.004 |     0.000 |     0.000 |       0.290 |         1 |      1.000 |      1.000 |      1.000 |
| loss_cluster |       0.684 |        0.679 |               0.128 |     10.068 |     0.000 |     0.000 |       0.379 |        10 |      0.087 |      0.305 |      0.495 |
| feature_gmm  |       0.109 |        0.068 |               0.286 |      1.602 |     0.300 |     0.000 |       0.392 |        10 |      0.286 |      0.452 |      0.686 |

### 5.1 Cumulative recall-by-rank

![Cumulative recall by rank](cumulative_recall_val.png)

### 5.2 Metric winners

- `Mean Prec` 最优：**loss_cluster** (0.684)
- `Union Prec` 最优：**loss_only** (0.679)
- `Recall@1` 最优：**loss_only** (1.000)
- `Recall@3` 最优：**loss_only** (1.000)
- `Recall@5` 最优：**loss_only** (1.000)
- `Best Slice Recall` 最优：**loss_only** (1.000)
- `Err Conc` 最优：**loss_cluster** (10.068)
- `DR @.25` 最优：**feature_gmm** (0.300)
- `DR @.50` 最优：**random** (0.000)
- `Attr Lift` 最优：**feature_gmm** (0.392)

### 5.3 为什么必须 multi-metric evaluation

- 不同 metric 的 winner 不一致：当前共有 **4** 个不同方法至少赢了一个核心指标：`feature_gmm`, `loss_cluster`, `loss_only`, `random`。
- 这说明 benchmark 不能只报一个总分，否则会把“找错样本”和“发现 error modes”混在一起。
- 当前结果更合理的解读是：不同方法在 concentration、budgeted recall、subgroup overlap、interpretability 上各有 trade-off。

## 6. Method-wise reading

### random
- mean precision=0.068, union precision=0.068, recall@1=0.112, recall@3=0.325, recall@5=0.526, best-slice recall=0.114, error concentration=1.00x, DR@0.25=0.000, DR@0.50=0.000, attribute lift=0.020, full union recall (diagnostic only)=1.000.
- slice 0: size=1975, prec=0.076, recall=0.112, err_conc=1.13x, best_ref=Male=0, group_iou=0.090; Wavy_Hair=1 (share=0.29, pop=0.28, lift=0.02); Male=1 (share=0.44, pop=0.43, lift=0.01)
- slice 1: size=2010, prec=0.077, recall=0.114, err_conc=1.13x, best_ref=Male=0, group_iou=0.092; Wavy_Hair=0 (share=0.74, pop=0.72, lift=0.02); Heavy_Makeup=0 (share=0.63, pop=0.61, lift=0.02)
- slice 2: size=1994, prec=0.067, recall=0.099, err_conc=0.98x, best_ref=Male=0, group_iou=0.093; Oval_Face=1 (share=0.30, pop=0.28, lift=0.02); Black_Hair=1 (share=0.22, pop=0.21, lift=0.02)

### loss_only
- mean precision=0.679, union precision=0.679, recall@1=1.000, recall@3=1.000, recall@5=1.000, best-slice recall=1.000, error concentration=10.00x, DR@0.25=0.000, DR@0.50=0.000, attribute lift=0.290, full union recall (diagnostic only)=1.000.
- slice 0: size=1986, prec=0.679, recall=1.000, err_conc=10.00x, best_ref=Male=0, group_iou=0.147; Male=0 (share=0.86, pop=0.57, lift=0.29); Black_Hair=0 (share=1.00, pop=0.79, lift=0.21)

### loss_cluster
- mean precision=0.684, union precision=0.679, recall@1=0.087, recall@3=0.305, recall@5=0.495, best-slice recall=0.128, error concentration=10.07x, DR@0.25=0.000, DR@0.50=0.000, attribute lift=0.379, full union recall (diagnostic only)=1.000.
- slice 0: size=163, prec=0.724, recall=0.087, err_conc=10.66x, best_ref=Blurry=1, group_iou=0.008; Wearing_Lipstick=0 (share=0.89, pop=0.55, lift=0.34); Heavy_Makeup=0 (share=0.90, pop=0.61, lift=0.29)
- slice 1: size=186, prec=0.737, recall=0.102, err_conc=10.85x, best_ref=Blurry=1, group_iou=0.029; Male=0 (share=0.85, pop=0.57, lift=0.28); Black_Hair=0 (share=1.00, pop=0.79, lift=0.21)
- slice 2: size=213, prec=0.732, recall=0.116, err_conc=10.79x, best_ref=Wavy_Hair=1, group_iou=0.028; Wavy_Hair=1 (share=0.72, pop=0.28, lift=0.45); Wearing_Lipstick=1 (share=0.88, pop=0.45, lift=0.43)

### feature_gmm
- mean precision=0.109, union precision=0.068, recall@1=0.286, recall@3=0.452, recall@5=0.686, best-slice recall=0.286, error concentration=1.60x, DR@0.25=0.300, DR@0.50=0.000, attribute lift=0.392, full union recall (diagnostic only)=1.000.
- slice 0: size=1075, prec=0.359, recall=0.286, err_conc=5.29x, best_ref=Male=0, group_iou=0.081; Male=0 (share=0.87, pop=0.57, lift=0.29); Black_Hair=0 (share=1.00, pop=0.79, lift=0.21)
- slice 1: size=534, prec=0.249, recall=0.099, err_conc=3.67x, best_ref=Bangs=1, group_iou=0.071; Wearing_Lipstick=1 (share=0.84, pop=0.45, lift=0.40); Heavy_Makeup=1 (share=0.76, pop=0.39, lift=0.37)
- slice 2: size=443, prec=0.205, recall=0.067, err_conc=3.03x, best_ref=Rosy_Cheeks=1, group_iou=0.063; Male=0 (share=0.99, pop=0.57, lift=0.42); Wearing_Lipstick=1 (share=0.85, pop=0.45, lift=0.41)

## 7. Robustness check

- 目的不是调优算法，而是验证 benchmark 结论不是某个单一超参偶然造成的。
- 采用 one-factor-at-a-time sweep：loss budget、num_slices、GMM components。

| Setting Group   | Method       | Overrides                            |   Recall@1 |   Recall@3 |   Recall@5 |   Mean Prec |   Err Conc |   DR @.25 |   Attr Lift |
|:----------------|:-------------|:-------------------------------------|-----------:|-----------:|-----------:|------------:|-----------:|----------:|------------:|
| loss_fraction   | loss_only    | loss_only.top_fraction=0.05          |      0.736 |      0.736 |      0.736 |       1.000 |     14.727 |     0.000 |       0.266 |
| loss_fraction   | loss_cluster | loss_cluster.top_loss_fraction=0.05  |      0.059 |      0.228 |      0.374 |       1.000 |     14.727 |     0.000 |       0.381 |
| loss_fraction   | loss_only    | loss_only.top_fraction=0.1           |      1.000 |      1.000 |      1.000 |       0.679 |     10.004 |     0.000 |       0.290 |
| loss_fraction   | loss_cluster | loss_cluster.top_loss_fraction=0.1   |      0.087 |      0.305 |      0.495 |       0.684 |     10.068 |     0.000 |       0.379 |
| loss_fraction   | loss_only    | loss_only.top_fraction=0.2           |      1.000 |      1.000 |      1.000 |       0.340 |      5.001 |     0.100 |       0.262 |
| loss_fraction   | loss_cluster | loss_cluster.top_loss_fraction=0.2   |      0.108 |      0.307 |      0.489 |       0.342 |      5.039 |     0.000 |       0.347 |
| num_slices      | loss_cluster | num_slices=5                         |      0.193 |      0.627 |      1.000 |       0.678 |      9.990 |     0.000 |       0.327 |
| num_slices      | feature_gmm  | num_slices=5                         |      0.286 |      0.452 |      0.686 |       0.189 |      2.781 |     0.000 |       0.354 |
| num_slices      | loss_cluster | num_slices=10                        |      0.087 |      0.305 |      0.495 |       0.684 |     10.068 |     0.000 |       0.379 |
| num_slices      | feature_gmm  | num_slices=10                        |      0.286 |      0.452 |      0.686 |       0.109 |      1.602 |     0.300 |       0.392 |
| gmm_components  | feature_gmm  | feature_gmm.n_components_per_class=3 |      0.371 |      0.490 |      0.991 |       0.111 |      1.639 |     0.300 |       0.372 |
| gmm_components  | feature_gmm  | feature_gmm.n_components_per_class=5 |      0.286 |      0.452 |      0.686 |       0.109 |      1.602 |     0.300 |       0.392 |

### 7.1 Summary

- `gmm_components` sweep: Recall@3 ranges from 0.452 to 0.490; best Recall@3 = feature_gmm (feature_gmm_comp=3).
- `gmm_components` sweep: best Mean Prec = feature_gmm (feature_gmm_comp=3), best DR @.25 = feature_gmm (feature_gmm_comp=3).
- `loss_fraction` sweep: Recall@3 ranges from 0.228 to 1.000; best Recall@3 = loss_only (loss_only_top=0.10).
- `loss_fraction` sweep: best Mean Prec = loss_only (loss_only_top=0.05), best DR @.25 = loss_only (loss_only_top=0.20).
- `num_slices` sweep: Recall@3 ranges from 0.305 to 0.627; best Recall@3 = loss_cluster (loss_cluster_k=5).
- `num_slices` sweep: best Mean Prec = loss_cluster (loss_cluster_k=10), best DR @.25 = feature_gmm (feature_gmm_k=10).
- These sweeps are for benchmark robustness only; they are not presented as algorithm tuning.

## 8. 当前最稳的结论

- benchmark 现在已经能区分 error concentration、budgeted recall、reference overlap 和 interpretability 四种不同能力。
- `Recall@K` 比旧的 full-union recall 更适合真实 triage 场景，也更有区分度。
- 如果复杂方法没有在所有指标上都赢，不应该把结论写成“复杂方法没用”；更合理的结论是 benchmark 揭示了不同 discovery behavior 的 trade-off。

## 9. 下一步

1. 跑 `scripts/04_compare.py` 生成主结果。
2. 跑 `scripts/06_robustness_check.py` 补最小鲁棒性实验。
3. 跑 `scripts/05_generate_assignment_md.py` 导出最新版总结。
4. 基于 `comparison_<split>.md`、`robustness_<split>.md` 和 `docs/slide_outline.md` 做最后 slides。
