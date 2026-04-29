# Report: Evaluation of an Error Mode Discovery Algorithm

## 1. Assignment 核心理解

### 1.1 考核目标（按当前结果回看）

本作业 **不主要考察**：

- 你能否训练一个更强的 `Blond_Hair` 分类器
- 你能否发明一个全新的 discovery 算法

本作业真正考察的是：

> 给定一个 error mode discovery 算法输出的一组 data partitions，
> **你如何设计 benchmark 来量化这些 partitions 的质量？**

这和 CARIAD 这类 AI Performance Management / model debugging 场景是直接对齐的：

- 输入：一个已经训练好的 perception/classification model
- 输入：一个声称能“发现错误模式”的 debugging tool
- 输出：**这个 tool 到底靠不靠谱？**

### 1.2 当前版本的核心回答

基于目前 `CelebA + Blond_Hair + val split` 的实验结果，这份工作的核心回答可以压缩成一句话：

> 一个好的 benchmark 不应该只奖励“找到了很多错误样本”，
> 还应该区分 **error harvesting**、**mode separation**、**subgroup overlap** 和 **interpretability**。

当前结果已经支持这个判断，因为：

- `loss_only` 在 `Recall@K` 上最强，但几乎没有 `Discovery Rate`
- `loss_cluster` 在 `Mean Prec` 和 `Err Conc` 上最强，但 `Recall@K` 不高
- `feature_gmm` 在 `DR @.25` 和 `Attr Lift` 上最强，但 `Union Prec` 很低

这说明 benchmark 的主任务不是给算法排一个单一总分，而是把不同 discovery behavior 分开。

### 1.3 本作业的“主贡献”应该怎么表述

如果用面试或汇报的语言来总结，最稳妥的表述是：

> The main contribution is a benchmark for evaluating error mode discovery quality on real data, not a new predictive model.

也就是说，这份工作真正有价值的部分是：

1. reference partition 的构造方法
2. multi-metric evaluation 的设计
3. 用一个简单但足够有 failure structure 的 classifier 验证 benchmark 的区分度

---

## 2. 技术方案

### 2.1 Classifier — 极简但足够有系统性错误

| 选择 | 当前设置 |
|---|---|
| 数据集 | CelebA |
| 目标属性 | `Blond_Hair` |
| 模型 | frozen pretrained ResNet-18 + linear head |
| 当前 split | `val` |
| 当前整体 error rate | **0.0679** |
| 当前整体 accuracy | **0.9321** 左右 |

这里故意把 classifier 保持得很简单，原因不是偷懒，而是 benchmark 的目标不同：

- benchmark 需要的是一个 **可分析的 failure profile**
- 不需要一个尽量压到极低 error 的 SOTA 模型
- 如果模型太复杂，后面的 error mode 解释反而容易被训练细节污染

**演讲里一句话**：

> “I use a frozen pretrained ResNet-18 with a linear head on `Blond_Hair`.  
> The model is intentionally simple: it only needs to exhibit stable subgroup failures for benchmarking.”

### 2.2 Discovery 算法 — 4 级阶梯

4 个算法不是为了证明谁最厉害，而是为了测试 benchmark 是否真的有区分力。

好的 benchmark 至少应该能区分：

- 完全随机的 partition
- 只会抓高 loss 样本的 baseline
- 能把高 loss 区域拆成多个 pocket 的方法
- 更接近 subgroup recovery 的结构化方法

#### (1) Random Partition（Floor）

```
输入: N 个样本
做法: 随机分成 K 组
输出: K 个 partitions
```

- 不使用 label、loss 或 feature 结构
- 作用是 metric sanity check

**当前结果验证**：

- `Mean Prec = 0.068`
- `Err Conc = 1.000`
- `DR @.25 = 0.000`
- `Attr Lift = 0.020`

这说明它确实只起到了 floor baseline 的作用，没有被 benchmark 错判成有效方法。

**一句话理解（中文）**：
`random` 只是把样本随便切开，用来检查 metric 会不会把无意义的分组错判成有效发现。

**One-line English**:
`random` simply partitions samples arbitrarily, so it serves as a sanity-check floor for the benchmark.

#### (2) Loss-only（最简单的 non-trivial baseline）

```
输入: 每个样本的 cross-entropy loss
做法: 按 loss 从高到低排序，取 top-K% 作为 1 个大 error partition
输出: 1 个 partition
```

- 只用了一个自然信号：loss
- 本质上是“hard-example bucket”

**当前结果验证**：

- `Recall@1 = Recall@3 = Recall@5 = 1.000`
- `Best Slice Recall = 1.000`
- `Union Prec = 0.679`
- `DR @.25 = 0.000`

这正说明它更适合 error harvesting，而不是 error mode discovery。

**一句话理解（中文）**：
`loss_only` 的本质是把最可疑的高 loss 样本集中捞出来，所以它很会抓错，但不会拆分错误类型。

**One-line English**:
`loss_only` collects the most suspicious high-loss samples into one bucket, so it is strong at error harvesting but weak at separating error modes.

#### (3) Loss + KMeans（structured high-loss baseline）

```
输入: 高 loss 样本 + 它们的 penultimate features
做法: 取 top-K% 高 loss 样本 → PCA 降维 → KMeans 聚类
输出: K 个 partitions
```

- 比 `loss_only` 多了“拆分”能力
- 能测试 benchmark 是否奖励更纯、更局部的 failure pocket
- 这里的 `penultimate features` 指的是模型倒数第二层输出的特征向量，也就是最终分类头之前的 embedding，不是人工属性
- 之所以用它，是因为它比 raw pixels 更紧凑、比 logits 保留更多语义结构，适合把“看起来相似 / 失败原因相近”的样本聚在一起

**当前结果验证**：

- `Mean Prec = 0.684`
- `Err Conc = 10.068`
- `Attr Lift = 0.379`
- `Recall@3 = 0.305`

这说明它确实在“纯度 / 局部性”上更强，但牺牲了 early recall。

**一句话理解（中文）**：
`loss_cluster` 先找高 loss 区域，再在这个区域里按特征相似性拆分，所以更容易找到小而纯的 failure pockets。

**One-line English**:
`loss_cluster` first focuses on high-loss samples and then splits them by feature similarity, making it good at finding small and pure failure pockets.

#### (4) Feature GMM（GEORGE-style，上限参考）

```
输入: 全部样本的 features + labels
做法: 对每个 class 单独做 GMM → component 视为 candidate subgroup
      → 按组内平均 loss 排序 → 取前 K 个
输出: K 个 partitions
```

- 使用 class-conditional 建模
- 目标不是极致纯度，而是更像真实 subgroup structure
- 这里的 `labels` 指的是目标任务的监督标签，也就是 `Blond_Hair` 的二分类标签，不是 CelebA 的 40 个细粒度属性
- 因此它 **没有** 违反 assignment 要求；discovery 阶段依然没有使用那些 held-out attributes，那 40 个属性只在 evaluation 阶段构造 reference partitions 时才会用到

**当前结果验证**：

- `DR @.25 = 0.300`
- `Attr Lift = 0.392`
- `Recall@5 = 0.686`
- `Union Prec = 0.068`

这说明它更擅长 subgroup overlap / interpretability，但不擅长给出高纯度 review pool。

**一句话理解（中文）**：
`feature_gmm` 用目标标签把样本按类别分开后再做特征建模，所以更像是在恢复潜在 subgroup，而不是只抓最尖锐的错误 pocket。

**One-line English**:
`feature_gmm` models features within each task label class, so it behaves more like latent subgroup recovery than sharp error-pocket detection.

#### 4 个算法的当前对比总结

| 算法 | 用了 loss? | 用了 features? | 输出多个 partition? | 当前最强项 |
|---|---|---|---|---|
| `random` | ❌ | ❌ | ✅ | sanity-check floor |
| `loss_only` | ✅ | ❌ | ❌ | `Recall@K` / `Best Slice Recall` |
| `loss_cluster` | ✅ | ✅ | ✅ | `Mean Prec` / `Err Conc` |
| `feature_gmm` | ✅（排序时） | ✅ | ✅ | `DR @.25` / `Attr Lift` |

### 2.3 Evaluation 框架 — 核心

#### 2.3.1 Reference Partition 构造

当前 benchmark 的核心设计是：

> discovery 阶段不能看 CelebA 的细粒度 attributes；  
> evaluation 阶段才用这些 held-out attributes 构造 reference partitions。

具体来说：

```
对每个非目标属性 A ∈ {Male, Young, Smiling, ...}：
  对 A 的每个值 v ∈ {0, 1}：
    group = {样本 x | x.A == v}
    error_rate(group) = 该 group 内分类器犯错的比例

按 error_rate 降序排列所有 (A, v) groups
取 top-K → 当前 K=10，作为 reference partitions
```

**当前使用的约束**：

- top-10 reference partitions
- minimum group size = 50
- minimum error count = 5

**为什么这样设计**：

| 决策 | 当前选择 | 理由 |
|---|---|---|
| reference 用 full subgroup 还是 error-only subset | **full subgroup** | 更接近“underperforming subgroup”的概念 |
| discovery 是否允许看 attributes | **不允许** | 保证 benchmark fairness |
| 单属性还是多属性组合 | **单属性** | 组合会爆炸，且难解释 |
| top-K 还是硬阈值 | **top-K** | 更稳定，也方便 sensitivity check |

#### 2.3.2 当前实际使用的 metrics

和 `plan.md` 里的设计目标一致，当前实现用一组互补指标来覆盖不同维度：

| Metric | 当前作用 |
|---|---|
| `Mean Prec` | 单个 slice 是否 error-dense |
| `Union Prec` | 合并后的 review pool 是否 error-dense |
| `Recall@1 / @3 / @5` | 固定 review budget 下能抓到多少错误 |
| `Best Slice Recall` | 单个最强 slice 能抓到多少错误 |
| `Err Conc` | slice 相对整体的错误密度放大倍数 |
| `DR @.25 / @.50` | 是否恢复出 attribute-defined subgroup |
| `Attr Lift` | slice 是否有可解释属性富集 |
| `Full Union Recall` | diagnostic only |

#### 2.3.3 Metric 定义（按当前实现口径）

**Metric ① Mean Precision**

```
Precision(p) = |errors ∩ p| / |p|
Mean_Prec = average over predicted partitions
```

- 意义：每个 predicted slice 里面有多大比例真是错分样本
- 偏好：小而纯的 error pockets

**一句话理解（中文）**：
`Mean Precision` 看的是“一个 slice 里面到底有多大比例真是错的”。

**One-line English**:
`Mean Precision` measures how error-dense each discovered slice is on average.

**Metric ② Union Precision**

```
Union_Prec = |errors ∩ union(predicted_partitions)| / |union(predicted_partitions)|
```

- 意义：如果把所有 predicted slices 合起来看，这个 review pool 是否“值”
- 偏好：集中式 review set

**一句话理解（中文）**：
`Union Precision` 看的是“把所有 slice 合起来后，这一整包样本值不值得人工检查”。

**One-line English**:
`Union Precision` measures whether the combined review pool is overall worth inspecting.

**Metric ③ Recall@K**

```
Recall@K = |errors ∩ union(top-K ranked predicted partitions)| / |all errors|
```

- 意义：人工只看前 K 个 slices 时，能抓到多少错误
- 当前最贴近真实 triage 场景

**一句话理解（中文）**：
`Recall@K` 看的是“如果人工只来得及看前 K 个 slice，能找回多少错误”。

**One-line English**:
`Recall@K` measures how many errors are recovered when a reviewer inspects only the top-K slices.

**Metric ④ Best Slice Recall**

```
Best_Slice_Recall = max over predicted partitions of Error_Recall(p)
```

- 意义：单个最强 slice 能覆盖多少错误
- 用于诊断 `loss_only` 这种“大 bucket”方法

**一句话理解（中文）**：
`Best Slice Recall` 看的是“最强的那一个 slice 单独就能覆盖多少错误”。

**One-line English**:
`Best Slice Recall` measures how many errors the single strongest slice can cover by itself.

**Metric ⑤ Error Concentration**

```
Err_Conc(p) = error_rate(p) / error_rate(overall)
Mean_Err_Conc = average over predicted partitions
```

- `1.0x` 表示不比随机好
- `10x` 表示该 slice 的错误密度大约是总体的 10 倍

**一句话理解（中文）**：
`Error Concentration` 看的是“这个 slice 的错误密度比全体样本高了多少倍”。

**One-line English**:
`Error Concentration` measures how many times more error-dense a slice is than the overall population.

**Metric ⑥ Discovery Rate**

```
对每个 reference partition g：
  matched(g) = 1  如果存在 predicted partition p 使得 IoU(p, g) ≥ τ

DR(τ) = Σ matched(g) / |reference partitions|
```

- 当前报告 `τ = 0.25` 和 `τ = 0.50`
- `0.25` 更宽松，`0.50` 更严格

**一句话理解（中文）**：
`Discovery Rate` 看的是“reference subgroups 里有多少个真的被某个 predicted slice 找回来了”。

**One-line English**:
`Discovery Rate` measures how many reference subgroups are actually recovered by at least one predicted slice.

**Metric ⑦ Attribute Lift**

```
对每个 predicted partition p：
  对每个 attribute A：
    lift(A) = partition_share(A=v) - population_share(A=v)
取最大 lift 的属性作为该 partition 的解释性强度
Mean_Attr_Lift = average over predicted partitions
```

- 它不是传统 purity 的 0/1 比例，而是“比全体样本更富集了多少”
- 更适合当前实现里比较不同 slice 的语义偏移程度

**一句话理解（中文）**：
`Attribute Lift` 看的是“一个 slice 是否在某些人类可理解属性上显著偏离总体分布”。

**One-line English**:
`Attribute Lift` measures whether a slice is strongly enriched for human-interpretable attributes relative to the population.

#### 2.3.4 Metric 之间的 trade-off（当前结果已经验证）

| 场景 | Recall@K | Err Conc | DR | Attr Lift | 当前代表 |
|---|---|---|---|---|---|
| 1 个大 hard-example bucket | **高** | 中-高 | 低 | 中 | `loss_only` |
| 多个小而纯的 pockets | 中低 | **高** | 低 | 高 | `loss_cluster` |
| 更 broad 的 subgroup-like slices | 中 | 低-中 | **高** | **高** | `feature_gmm` |
| 随机切片 | 低 | 约 1.0x | 低 | 低 | `random` |

**关键观察**：

> 当前结果并没有给出“一个全局赢家”，  
> 反而恰恰说明 multi-metric evaluation 是必要的。

---

## 3. Related Work 与本 benchmark 的关系

### 3.1 Group robustness：group 已知时怎么训

**GroupDRO**

- 假设 group 标注已知
- 目标是优化 worst-group performance
- 与本作业的关系：提供了 `CelebA + Blond_Hair` 这种经典 spurious correlation setting
- 局限：它不回答“unknown error mode 如何发现与评估”

**JTT**

- 第一次训练找到错分样本
- 第二次训练对这些样本加权
- 与本作业的关系：JTT 的第一步本质上就很像 `loss_only`

### 3.2 Slice discovery：不知道 groups 时怎么找

**GEORGE**

- class-conditional GMM on feature space
- 与本作业的关系：`feature_gmm` 是简化版 GEORGE baseline

**Domino**

- 强调 systematic slice discovery
- 评价常偏向 `Precision-at-k`
- 与本作业的关系：提醒我们 precision 不够，必须补 recall / overlap / interpretability

**Spotlight**

- 强调高 loss 区域的发现
- F1 常会把 precision / recall trade-off 混在一起
- 与本作业的关系：我们把这些维度拆开分别报告

### 3.3 Evaluation benchmark：本作业最相关

**SpotCheck / PlaneSpot**

- 核心问题是：blindspot discovery method 到底怎么评估
- 提出 precision / recall / discovery rate
- 与本作业的关系：`DR` 的思想和我们最接近

**DEIM / Human evaluation**

- 提醒我们“发现错误”和“可解释”不是一回事
- 与本作业的关系：支持把 interpretability 维度纳入 benchmark

### 3.4 文献中的 evaluation 缺口

| 研究线 | 常见做法 | 仍然缺的东西 |
|---|---|---|
| robustness 论文 | worst-group accuracy | 不评 discovery 质量 |
| slice discovery 论文 | precision 或 F1 | 不足以分解 trade-off |
| synthetic benchmark | DR / FDR | 真实数据上的可解释性不足 |
| human study | coherence / correctness | 难以 scale |

**当前 benchmark 的定位**：

> 在同一个真实图像数据集上，用一组互补指标同时评估 error harvesting、mode separation、subgroup overlap 和 interpretability。

---

## 4. Main results

### 4.1 主结果表

| Method       |   Mean Prec |   Union Prec |   Best Slice Recall |   Err Conc |   DR @.25 |   DR @.50 |   Attr Lift |   # Parts |   Recall@1 |   Recall@3 |   Recall@5 |
|:-------------|------------:|-------------:|--------------------:|-----------:|----------:|----------:|------------:|----------:|-----------:|-----------:|-----------:|
| random       |       0.068 |        0.068 |               0.114 |      1.000 |     0.000 |     0.000 |       0.020 |        10 |      0.112 |      0.325 |      0.526 |
| loss_only    |       0.679 |        0.679 |               1.000 |     10.004 |     0.000 |     0.000 |       0.290 |         1 |      1.000 |      1.000 |      1.000 |
| loss_cluster |       0.684 |        0.679 |               0.128 |     10.068 |     0.000 |     0.000 |       0.379 |        10 |      0.087 |      0.305 |      0.495 |
| feature_gmm  |       0.109 |        0.068 |               0.286 |      1.602 |     0.300 |     0.000 |       0.392 |        10 |      0.286 |      0.452 |      0.686 |

### 4.2 Metric winners

- `Mean Prec` 最优：**loss_cluster** (0.684)
- `Union Prec` 最优：**loss_only** (0.679，与 `loss_cluster` 持平)
- `Recall@1` 最优：**loss_only** (1.000)
- `Recall@3` 最优：**loss_only** (1.000)
- `Recall@5` 最优：**loss_only** (1.000)
- `Best Slice Recall` 最优：**loss_only** (1.000)
- `Err Conc` 最优：**loss_cluster** (10.068)
- `DR @.25` 最优：**feature_gmm** (0.300)
- `Attr Lift` 最优：**feature_gmm** (0.392)

**需要单独说明的一点**：

- `DR @.50` 当前所有方法都是 **0.000**
- 因此它在这个版本里不是有区分度的 headline metric
- 更合理的解释是：严格 IoU 阈值下，目前没有方法真正恢复出很紧的 reference subgroup

### 4.3 Cumulative recall-by-rank

![Cumulative recall by rank](../outputs/blond_hair_benchmark/cumulative_recall_val.png)

这张图的解读很直接：

- `loss_only` 在 rank-1 就达到全部错误覆盖
- `loss_cluster` 前几个 slices 只覆盖一部分错误，但逐步累积后最终也能覆盖全部
- `feature_gmm` 的前几个 slices 比 `loss_cluster` 更早抓到较多错误，但纯度更低

### 4.4 为什么这些结果是合理的

#### (1) `loss_only` 强在 error harvesting

`loss_only` 的结果是：

- `Recall@1/3/5 = 1.000`
- `Best Slice Recall = 1.000`
- `Union Prec = 0.679`
- `DR @.25 = 0.000`

这很符合它的设计：它直接把高 loss 样本收成一个大 bucket，所以天然擅长抓错；但因为它没有 mode separation，和 reference subgroup 的 IoU 会被这个大组稀释。

#### (2) `loss_cluster` 强在 pocket purity

`loss_cluster` 的结果是：

- `Mean Prec = 0.684`
- `Err Conc = 10.068`
- `Attr Lift = 0.379`
- `Recall@3 = 0.305`

这说明它把 high-loss region 拆成了更小、更纯、更语义一致的 pockets。它不像 `loss_only` 那样“一把抓”，但更接近 practitioner 真正需要的局部错误模式。

#### (3) `feature_gmm` 强在 subgroup overlap

`feature_gmm` 的结果是：

- `DR @.25 = 0.300`
- `Attr Lift = 0.392`
- `Recall@5 = 0.686`
- `Union Prec = 0.068`

这说明它找出来的 slices 更 broad，纯度低，但更像完整 subgroup。因此它在 overlap 和 interpretability 上最强，但在“review pool 值不值”这件事上并不强。

#### (4) `random` 证明 benchmark 没坏

`random` 的结果接近整体 error rate 和 1.0x concentration，这说明：

- 当前 metrics 没有把随机 partition 误判成有效 slice
- benchmark 至少通过了最基本的 sanity check

### 4.5 当前结果最重要的故事

如果只报一个指标，会得出完全不同的结论：

- 只看 `Recall@K`：`loss_only` 最好
- 只看 `Err Conc` / `Mean Prec`：`loss_cluster` 最好
- 只看 `DR` / `Attr Lift`：`feature_gmm` 最好

因此，当前结果最合理的叙事不是“谁赢了”，而是：

1. `loss_only` 代表 **high-recall error harvesting**
2. `loss_cluster` 代表 **sharp pocket discovery**
3. `feature_gmm` 代表 **coarse subgroup recovery**

这正是 benchmark 有效的证据。

---

## 5. Method-wise reading

### 5.1 random

**headline**：

- `Mean Prec = 0.068`
- `Union Prec = 0.068`
- `Recall@3 = 0.325`
- `Err Conc = 1.00x`
- `Attr Lift = 0.020`

**解读**：

- 这些数基本都在“随机附近”
- 它能覆盖一些错误，只是因为样本量大、最终 union 会越来越大
- 但它没有任何真正意义上的结构发现能力

**结论**：

`random` 的作用仅仅是 floor baseline。当前结果说明 benchmark 不会把 trivial partitioning 误判成有效 discovery。

### 5.2 loss_only

**headline**：

- 单个 slice，`size = 1986`
- `prec = 0.679`
- `recall = 1.000`
- `err_conc = 10.00x`
- `best_ref = Male=0`

**属性富集**：

- `Male=0`：slice 内 86.4%，总体 57.4%，lift = 0.290
- `Black_Hair=0`：slice 内 99.7%，总体 79.1%，lift = 0.206
- `Wearing_Lipstick=1`：slice 内 64.2%，总体 44.6%，lift = 0.196

**解读**：

- 它确实把一个和 `Male=0` 相关的错误区域集中抓出来了
- 但它只有 1 个大 slice，所以无法拆出多种不同 mode
- 它更像 triage 的第一步，而不是完整的 mode discovery 方案

### 5.3 loss_cluster

**headline**：

- `Mean Prec = 0.684`
- `Err Conc = 10.07x`
- `Attr Lift = 0.379`
- `Recall@3 = 0.305`

**代表性 slices**：

- slice 0：`size=163`, `prec=0.724`, `err_conc=10.66x`, `best_ref=Blurry=1`
- slice 1：`size=186`, `prec=0.737`, `err_conc=10.85x`, `best_ref=Blurry=1`
- slice 2：`size=213`, `prec=0.732`, `err_conc=10.79x`, `best_ref=Wavy_Hair=1`

**解读**：

- 前几个 slice 都很小，但纯度很高
- 特别是 slice 2 对 `Wavy_Hair=1`、`Wearing_Lipstick=1`、`Male=0` 的富集很明显
- 这说明它能在 high-loss region 内切出更有语义结构的局部 pocket

**结论**：

`loss_cluster` 更接近“error mode discovery”的经典直觉：不是覆盖最多错误，而是把错误拆成多个可解释的失败类型。

### 5.4 feature_gmm

**headline**：

- `Recall@1 = 0.286`
- `Recall@3 = 0.452`
- `Recall@5 = 0.686`
- `DR @.25 = 0.300`
- `Attr Lift = 0.392`

**代表性 slices**：

- slice 0：`size=1075`, `prec=0.359`, `err_conc=5.29x`, `best_ref=Male=0`
- slice 1：`size=534`, `prec=0.249`, `err_conc=3.67x`, `best_ref=Bangs=1`
- slice 2：`size=443`, `prec=0.205`, `err_conc=3.03x`, `best_ref=Rosy_Cheeks=1`

**解读**：

- 这些 slices 明显比 `loss_cluster` 大
- 纯度低，但 attribute enrichment 更强，也更容易与完整 subgroup 重叠
- 所以它更适合回答“模型是不是在某一类人群 / 属性群体上有系统性偏差”

**结论**：

`feature_gmm` 不是 sharp pocket detector，而是 subgroup-style discovery baseline。

---

## 6. Robustness check

### 6.1 目的

robustness sweep 的目的不是“调一个最强算法”，而是回答：

> 当前 benchmark 的主结论，是不是某一个超参数碰巧造成的？

当前只做最小但关键的 one-factor-at-a-time sweep：

- loss budget
- num_slices
- GMM components

### 6.2 Robustness sweep 表

| Setting Group   | Method       | Overrides                            |   Recall@1 |   Recall@3 |   Recall@5 |   Mean Prec |   Err Conc |   DR @.25 |   Attr Lift |
|:----------------|:-------------|:-------------------------------------|-----------:|-----------:|-----------:|------------:|-----------:|----------:|------------:|
| loss_fraction   | loss_only    | loss_only.top_fraction=0.05          |      0.736 |      0.736 |      0.736 |       1.000 |     14.727 |     0.000 |       0.266 |
| loss_fraction   | loss_cluster | loss_cluster.top_loss_fraction=0.05  |      0.059 |      0.228 |      0.374 |       1.000 |     14.727 |     0.000 |       0.381 |
| loss_fraction   | loss_only    | loss_only.top_fraction=0.10          |      1.000 |      1.000 |      1.000 |       0.679 |     10.004 |     0.000 |       0.290 |
| loss_fraction   | loss_cluster | loss_cluster.top_loss_fraction=0.10  |      0.087 |      0.305 |      0.495 |       0.684 |     10.068 |     0.000 |       0.379 |
| loss_fraction   | loss_only    | loss_only.top_fraction=0.20          |      1.000 |      1.000 |      1.000 |       0.340 |      5.001 |     0.100 |       0.262 |
| loss_fraction   | loss_cluster | loss_cluster.top_loss_fraction=0.20  |      0.108 |      0.307 |      0.489 |       0.342 |      5.039 |     0.000 |       0.347 |
| num_slices      | loss_cluster | num_slices=5                         |      0.193 |      0.627 |      1.000 |       0.678 |      9.990 |     0.000 |       0.327 |
| num_slices      | feature_gmm  | num_slices=5                         |      0.286 |      0.452 |      0.686 |       0.189 |      2.781 |     0.000 |       0.354 |
| num_slices      | loss_cluster | num_slices=10                        |      0.087 |      0.305 |      0.495 |       0.684 |     10.068 |     0.000 |       0.379 |
| num_slices      | feature_gmm  | num_slices=10                        |      0.286 |      0.452 |      0.686 |       0.109 |      1.602 |     0.300 |       0.392 |
| gmm_components  | feature_gmm  | feature_gmm.n_components_per_class=3 |      0.371 |      0.490 |      0.991 |       0.111 |      1.639 |     0.300 |       0.372 |
| gmm_components  | feature_gmm  | feature_gmm.n_components_per_class=5 |      0.286 |      0.452 |      0.686 |       0.109 |      1.602 |     0.300 |       0.392 |

### 6.3 结果解释

#### (1) loss budget sweep

- 当 `top_fraction` 从 `0.10` 提到 `0.20` 时，`loss_only` 的 `Mean Prec` 从 `0.679` 掉到 `0.340`
- 同时 `Err Conc` 从 `10.004` 掉到 `5.001`

这说明 bucket 越大，recall 可能继续高，但 slice 纯度和 concentration 会明显变差。

#### (2) num_slices sweep

- `loss_cluster` 从 `k=10` 改到 `k=5` 后，`Recall@3` 从 `0.305` 提高到 `0.627`
- 但 `Mean Prec` 仍然维持在 `0.678` 左右

这说明 slice granularity 对 early triage 很敏感，但 benchmark 的结论没有翻车。

#### (3) GMM components sweep

- `feature_gmm` 从 `5` 个 components 改到 `3` 个，`Recall@3` 从 `0.452` 到 `0.490`
- `DR @.25` 维持在 `0.300`

这说明 subgroup overlap 这个结论相对稳定，而 recall 会随着 granularity 变化有一定波动。

### 6.4 Robustness 小结

当前 sweep 支持两个判断：

1. benchmark 对 granularity 和 budget 是敏感的，而且这种敏感性是有意义的
2. 主结论稳定不变：不同方法仍然分别偏好 recall、concentration 和 subgroup overlap

---

## 7. 当前最稳的结论

### 7.1 关于 benchmark 本身

- benchmark 现在已经能区分 `error harvesting`、`sharp pocket discovery`、`subgroup overlap` 和 `interpretability`
- `Recall@K` 比 `Full Union Recall` 更适合作为 headline metric
- `DR @.50` 在当前版本没有区分度，因此不能过度解读

### 7.2 关于不同 discovery behavior

| 方法 | 更像什么 |
|---|---|
| `loss_only` | 高效的 error harvesting 工具 |
| `loss_cluster` | 高纯度的 local failure pocket 工具 |
| `feature_gmm` | 粗粒度 subgroup recovery 工具 |

### 7.3 这份结果真正证明了什么

当前最重要的结论不是：

- “复杂方法一定更强”
- “某一个方法全局最好”

而是：

> benchmark 成功揭示了不同 discovery behavior 的 trade-off。  
> 这正是一个 evaluation framework 应该做到的事情。

### 7.4 当前边界

- 当前只在 `CelebA + Blond_Hair + val` 上验证
- attribute-defined reference groups 仍然只是 proxy，不是完美 oracle
- `DR @.50 = 0` 说明 reference recovery 在严格阈值下仍然偏弱

---

## 8. 下一步

### 8.1 如果继续强化实验

1. 补 `test` split，检查 trade-off 是否保持
2. 替换一个 target attribute，例如 `Smiling`，验证 benchmark 是否不依赖单一任务
3. 增加 qualitative slice grids，强化 pocket vs subgroup 的视觉证据

### 8.2 如果继续强化 presentation

1. 把第 4 节和第 7 节压缩成 2-3 页 slide-ready summary
2. 在讲稿里把 `loss_only / loss_cluster / feature_gmm` 三种行为直接对应到三种 debugging use case
3. 把 “为什么不能只看一个 metric” 做成一页单独结论图
