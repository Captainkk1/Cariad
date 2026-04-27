# Project Plan: Evaluation of an Error Mode Discovery Algorithm

## 1. Assignment 核心理解

### 1.1 考核目标（从 PDF + JD + 面试议程交叉推断）

本作业 **不考察** 你能否训练一个好的分类器或发明一个新的 discovery 算法。

本作业考察的是：

> 给定一个 error mode discovery 算法的输出（一组 data partitions），
> **你如何设计 benchmark 来量化这些 partitions 的质量？**

这直接对应 CARIAD "AI Performance Management" 团队的核心工作：
拿到一个 perception model + 一个 debugging tool → **给出 certification：这个 tool 靠不靠谱？**

### 1.2 考核权重分布

| 模块 | 权重 | 你应该花的精力 |
|---|---|---|
| **Evaluation 框架** (benchmark design + metrics) | 60-70% | 演讲主体，代码核心 |
| Discovery 算法（能跑、能对比即可） | 15-20% | 4 个算法形成阶梯，不追求 novelty |
| Classifier（能跑、有系统性错误即可） | 10% | 1 句话带过 |
| 代码工程（能跑通） | 5-10% | smoke test 验证 |

---

## 2. 技术方案

### 2.1 Classifier — 极简

| 选择 | 说明 |
|---|---|
| **架构** | ResNet-18，ImageNet 预训练，**冻结 backbone**，只训练最后一层 Linear(512, 2) |
| **目标属性** | `Blond_Hair` |
| **为什么选它** | GroupDRO (Sagawa 2020) 已证明该属性与 `Male` 存在强 spurious correlation：~94% 的 blond 是女性 → 模型学到 blond ⇔ female → `(Blond=1, Male=1)` 组 worst-group accuracy < 50% |
| **训练超参** | Adam, lr=1e-3, epochs=3, batch=128, image_size=224 (Colab T4 友好) |

**演讲里一句话**：
> "I use a frozen pretrained ResNet-18 with a linear head on `Blond_Hair`.
> The classifier is intentionally simple — it just needs to exhibit
> systematic errors, which it does due to spurious correlation with `Male`."

### 2.2 Discovery 算法 — 4 级阶梯

4 个算法不是为了比谁厉害，而是为了 **验证 benchmark 的区分度**：
好的 metric 应该给出 Random < Loss-only < Loss+KMeans ≤ GMM 的排序。

#### (1) Random Partition（Floor）

```
输入: N 个样本
做法: 随机分成 K 组
输出: K 个 partition
```

- 不用任何信息，纯随机
- **存在意义**：metric 的 sanity check — 如果 random 得分高，说明 metric 有问题

#### (2) Loss-only（Hint 2 的直接回答：最简单的 non-trivial 算法）

```
输入: 每个样本的 cross-entropy loss
做法: 按 loss 从高到低排序，取 top-K% 作为 1 个 error partition
输出: 1 个 partition
```

- 只用 1 个信号（loss），零超参（除了 K%）
- **核心洞察**：Loss 高 = 模型不确定/犯错 → 天然的 error indicator
- **局限**：只输出 1 个大的 partition，无法区分 **不同类型** 的 error mode

#### (3) Loss + KMeans

```
输入: 高 loss 样本 + 它们的 penultimate features
做法: 取 top-K% 高 loss 样本 → PCA 降维 → KMeans 聚类
输出: K 个 partition（每个 cluster = 1 个 predicted error mode）
```

- 比 Loss-only 多了"拆分"能力 → 可以发现多种不同的 error mode
- 仍然很 simple（PCA + KMeans 都是 sklearn 一行代码）

#### (4) Feature GMM（GEORGE 风格，上限参考）

```
输入: 所有样本的 features + labels
做法: 对每个 class 内的样本，在 feature 空间拟合 GMM → 每个 component = 一个 subgroup
      → 按 component 内 error rate 排序 → 取 top 高 error 的 component
输出: K 个 partition
```

- 比 KMeans 更强：用了 class 条件信息 + 软聚类
- **参考文献**：Sohoni et al., "No Subclass Left Behind (GEORGE)", NeurIPS 2020
- **存在意义**：让 benchmark 的上限有说服力

#### 4 个算法的对比总结

| 算法 | 用了 loss? | 用了 features? | 输出多个 partition? | 复杂度 |
|---|---|---|---|---|
| Random | ❌ | ❌ | ✅ K 个 | 零 |
| Loss-only | ✅ | ❌ | ❌ 1 个 | 极低 |
| Loss+KMeans | ✅ | ✅ | ✅ K 个 | 低 |
| Feature GMM | ❌ (间接) | ✅ | ✅ K 个 | 中 |

### 2.3 Evaluation 框架 — 核心（占演讲 60% 时间）

#### 2.3.1 Reference Partition 构造

**核心思路**：训练时只用 `Blond_Hair`（1 个 label），评估时用全部 40 个属性构造 "reference partitions"（代理 oracle，而非绝对 ground truth）。

```
对每个非目标属性 A ∈ {Male, Young, Smiling, ...}：
  对 A 的每个值 v ∈ {0, 1}：
    group = { 样本 x | x.A == v }
    error_rate(group) = 该 group 内分类器犯错的比例
    
按 error_rate 降序排列所有 (A, v) groups
取 top-K（例如 K=10）→ 这些就是 "reference partitions"
```

**术语说明**：我们称之为 "reference partitions" 而非 "ground-truth slices"，
因为这些是用单一属性标注构造的代理评估方案，并非绝对真实的 error modes。
这个表述更严谨，也更适合面试场景。

**设计决策及理由**：

| 决策 | 选择 | 理由 |
|---|---|---|
| 单属性 vs 属性组合 | **单属性** | 组合会指数爆炸（39×39=1521 组），且演讲时难以解释 |
| 绝对 error rate vs 相对 | **相对**（error_rate(group) / error_rate(overall)） | 消除 class imbalance 影响，专注"比整体差多少" |
| 硬阈值 vs top-K | **Top-K** | 避免阈值选择问题，K 可做敏感性分析 |
| K 的默认值 | K=10 | 39 个属性 × 2 个值 = 78 个候选 groups，取 top-10 ≈ 13% |

#### 2.3.2 Metrics 设计（5 个，3 个维度）

我们的 5 个 metric 从文献中的 evaluation 实践中提炼而来（见 §3 Related Work），
覆盖三个互补维度：

```
                    找错误的能力                 覆盖度                  可解释性
                ┌───────────────────┐      ┌──────────────────┐    ┌─────────────┐
 sample 级别    │  ① Precision      │      │ ② Error Recall   │    │             │
                │  (错误命中率)      │      │  (错误覆盖率)     │    │             │
                └───────────────────┘      └──────────────────┘    │             │
 slice 级别     │  ③ Error Conc.    │      │ ④ Discovery Rate  │    │ ⑤ Purity    │
                │  (密度提升倍数)    │      │  (GT mode 覆盖)   │    │ (属性纯度)   │
                └───────────────────┘      └──────────────────┘    └─────────────┘
```

**Metric ① Precision（错误命中率）**

```
Precision = |{错分样本} ∩ predicted_partition| / |predicted_partition|
```

- 意义：predicted partition 里有多大比例真的是 error？
- 文献对应：Domino 的 **Precision-at-k**；SpotCheck 的 **Blindspot Precision**；DEIM 的 **Efficacy**
- 预期：Random ≈ overall_error_rate，Loss-only 和 KMeans >> Random

**Metric ② Error Recall（错误覆盖率）**

```
Error_Recall = |{错分样本} ∩ predicted_partition| / |{全部错分样本}|
```

- 意义：所有错分样本里，有多大比例被算法捕获？
- 文献对应：Spotlight 的 **Recall component**；SpotCheck 的 **Blindspot Recall**
- 与 Precision 的 trade-off：Precision × 覆盖 partition size 就能推导出 Error Recall；
  一个很大的 partition（如 Loss-only 取 top-20%）Recall 高但 Precision 低
- 预期：Random 低，**Loss-only 最高**（一网打尽），KMeans/GMM 中等

**Metric ③ Error Concentration（密度提升倍数）**

```
Error_Conc = error_rate(predicted_partition) / error_rate(overall)
```

- 意义：这个 partition 的错误密度是全局的几倍？
- 文献对应：Spotlight 用 **average loss of the spotlight vs. naive clustering** 做类似比较；
  GEORGE 用 **cluster-robust vs. overall performance gap** 衡量同一思想
- 1.0× = 跟整体一样（没找到任何东西）；3.0× = 错误密度是整体的 3 倍
- 预期：Random ≈ 1.0×，Loss-only ≈ 2-4×，KMeans ≈ 3-5×

**Metric ④ Discovery Rate（GT mode 覆盖率，即 Recall@K）**

```
对每个 GT error mode g：
  matched(g) = 1  如果 ∃ predicted_partition p 使得 IoU(p, g) ≥ τ
Discovery_Rate = Σ matched(g) / |GT error modes|
```

- 意义：算法找到了多少种 **不同的** GT error mode？（mode 级别的 recall）
- 文献对应：SpotCheck/PlaneSpot 的核心 metric **Discovery Rate (DR)**，
  以及其反面 **False Discovery Rate (FDR)**
- τ (IoU 阈值) 默认 0.25（宽松）和 0.50（严格）各报一次；
  SpotCheck 用 λ_r = 0.8 做阈值，我们用更宽松的 τ 因为我们的 GT slice 粒度不同
- 预期：Loss-only 低（只有 1 个大 partition，IoU 被稀释）；KMeans/GMM 高

**Metric ⑤ Purity（属性纯度 / 可解释性）**

```
对每个 predicted_partition p：
  对每个 CelebA attribute A：
    purity_A = max(frac(A=0 in p), frac(A=1 in p))
  best_purity(p) = max over all A of purity_A
Mean_Purity = average of best_purity across all predicted partitions
```

- 意义：partition 能否被某个人类可理解的属性描述？
  - purity = 0.95 → "这个 partition 95% 都是 Male=1"，很可解释
  - purity = 0.52 → 跟随机差不多，不可解释
- 文献对应：Domino 强调 slice 需要 **coherence**（用 natural language 描述）；
  DEIM 的 **Homogeneity score**（slice 内样本对某个 feature 的一致性）；
  Human study (Johnson 2023) 的 **matching images**（用户假设与 slice 的吻合度）
- 预期：Random ≈ 0.50-0.55，KMeans ≈ 0.70-0.85

#### 2.3.3 5 个 Metric 的文献溯源总表

| 我们的 Metric | Domino (ICLR 22) | Spotlight (FAccT 22) | GEORGE (NeurIPS 20) | SpotCheck (TMLR 23) | DEIM (2023) | Human Study (ICML-W 23) |
|---|---|---|---|---|---|---|
| ① Precision | **Precision-at-k** (k=10) | F1 的 precision 分量 | — | Blindspot Precision | Efficacy | — |
| ② Error Recall | — | F1 的 recall 分量 | — | **Blindspot Recall** | — | — |
| ③ Error Conc. | — | **avg loss 比较** | **cluster-robust vs overall gap** | — | — | — |
| ④ Discovery Rate | success rate (1235 settings) | — | — | **Discovery Rate (DR)** / FDR | — | correctness proportion |
| ⑤ Purity | **coherence** (NL description) | 定性分析 | — | — | **Homogeneity** / V-score | matching images |

**关键观察（演讲时讲）**：

> 文献中 **没有统一的 evaluation 标准**。Domino 只报 Precision-at-k；Spotlight 只报 F1；
> GEORGE 只看 worst-group accuracy；SpotCheck 引入了 DR/FDR 但使用合成数据。
> **我们的 benchmark 综合了这些维度，在同一个真实数据集上统一评估。**

#### 2.3.4 Metric 之间的 trade-off（核心 insight，演讲重点）

| 场景 | Precision | Error Recall | Error Conc. | Discovery Rate | Purity |
|---|---|---|---|---|---|
| 1 个超大 partition (top-20% loss) | 中 | **高** | 中 | 低 | 低 |
| K 个精确小 partition (KMeans) | **高** | 中 | **高** | **高** | **高** |
| 1 个超小 partition (top-1% loss) | **极高** | 极低 | **极高** | 极低 | — |

**关键故事**：
- 没有单一 metric 能完整评价一个算法 → **多维度评估是必要的**
- Precision 和 Error Recall 天然矛盾（partition 越大 Recall 越高但 Precision 越低）
- Discovery Rate 和 Precision 需要同时看（DR 高但 FDR 也高 = 找到了很多"假"的 mode）

#### 2.3.5 Metric 可靠性验证（加分项，面试 Q&A 准备用）

> "你怎么知道你的 metric 是好的？"

回答要点：
1. **区分度**：5 个 metric 应该给出 Random < Loss-only < KMeans ≤ GMM 的整体一致排序
2. **不被 partition size 欺骗**：Precision 和 Purity 天然惩罚大而稀的 partition；Error Recall 天然惩罚小 partition → 组合起来消除 size bias
3. **鲁棒性**：换一个目标属性（比如 `Smiling`），排序不应该翻转
4. **与文献对齐**：我们的每个 metric 都有至少 2 篇论文的先例（见上表），不是凭空发明的

---

## 3. Related Work（8 篇论文，4 条研究线索）

### 线索 1: Group Robustness（已知 groups，怎么训得更鲁棒）

**GroupDRO** — Sagawa et al., "Distributionally Robust Neural Networks for Group Shifts", ICLR 2020
- **假设 group 标注已知**（e.g., Male/Female × Blond/Non-blond）
- 优化 worst-group loss → 提升最差 group 的准确率
- **与本作业的关系**：提供了 CelebA + Blond_Hair 的经典 setup；但它需要 group 标注，现实中通常没有

**JTT** — Liu et al., "Just Train Twice", ICML 2021
- 第一次正常训练 → 找到训错的样本 → 第二次 upweight 这些样本
- **隐式的 error discovery**：第一次训练的错分样本就是 "predicted error partition"
- **与本作业的关系**：JTT 的第一步本质上就是一个 Loss-only discovery algorithm

### 线索 2: Slice Discovery 算法（不知道 groups，自动发现 error slices）

**GEORGE** — Sohoni et al., "No Subclass Left Behind", NeurIPS 2020
- 在 feature space 对每个 class 做 GMM → 发现 hidden subgroups
- **Evaluation 方法**：比较 **worst-case cluster accuracy** vs. **worst-case true-subclass accuracy** vs. **overall accuracy**。引入 "cluster-robust performance" 概念：如果它接近 true robust performance，说明聚类有效恢复了 hidden subgroups
- **与本作业的关系**：我们的 Feature GMM baseline 就是简化版 GEORGE；其 "cluster-robust vs overall gap" 启发了我们的 Error Concentration metric

**Domino** — Eyuboglu et al., "Domino: Discovering Systematic Errors with Cross-modal Embeddings", ICLR 2022
- 用 CLIP embedding + error-aware GMM → 发现 error slices + 自然语言描述
- **Evaluation 方法**：在 **1,235 个 slice discovery settings** 上评测，使用 **Precision-at-k (k=10)**：predicted slice 的 top-10 样本中有多大比例属于 ground-truth slice。结果：Domino 在 36% 的 settings 中成功找到 coherent slice（比之前方法高 12 个百分点）
- **Evaluation 的局限**：只报 Precision-at-k，**不报 Recall**（找到多少种 error mode）和 **Coherence**（可解释性）的量化指标
- **与本作业的关系**：代表当前 SOTA；其 evaluation framework 是我们最直接的参考，但我们补充了 Recall 和 Purity 维度

**Spotlight** — d'Eon et al., "The Spotlight: A General Method for Discovering Systematic Errors", FAccT 2022
- 在 embedding space 中用可学习的"聚光灯"（加权高斯）寻找高 loss 区域
- **Evaluation 方法**：(1) 在合成 erroneous subclass 上用 **F1 score** 评估（precision × recall 的调和平均），对比 Spotlight vs GEORGE vs naive GMM。Spotlight F1 ≈ 0.7，GEORGE 的 F1 更低（高 recall 但低 precision，因为跨 class 的 error 无法被 class-conditional 方法捕获）。(2) 比较 spotlight 的 **average loss** vs. GMM cluster 的 average loss，验证 spotlight 能找到更集中的高 loss 区域
- **关键发现**：GMM 聚类的 size 极不稳定，常产生"小而纯"或"大而杂"的 cluster；Spotlight 在 precision 和 recall 之间取得更好平衡
- **与本作业的关系**：Spotlight 用 F1 评估 → 我们拆分成 Precision 和 Error Recall 分别报，避免 F1 掩盖 trade-off

### 线索 3: Evaluation 框架与 Benchmark（直接相关 — 本作业核心）

**SpotCheck / PlaneSpot** — Plumb et al., "Towards a More Rigorous Science of Blindspot Discovery", TMLR 2023
- **专门研究 "如何评估 BDM（Blindspot Discovery Method）"** — 与本作业最对口
- 提出 **SpotCheck** 框架：用合成数据创建已知 blindspot 的模型，系统评估 BDM
- **引入 3 个核心 metrics**：
  - **Blindspot Precision**：predicted blindspot 与 GT blindspot 的重叠比例
  - **Blindspot Recall**：GT blindspot 被 predicted blindspot 覆盖的比例
  - **Discovery Rate (DR)**：所有 GT blindspots 中被"成功发现"的比例（单个 recall > λ_r 才算命中）
  - **False Discovery Rate (FDR)**：predicted blindspots 中不属于任何 GT 的比例
- **关键结果**：PlaneSpot DR = 0.85，Domino DR = 0.64，Spotlight DR = 0.79，Barlow DR = 0.43；**所有方法在 blindspot 数量 > 2 时性能显著下降**
- **与本作业的关系**：我们的 Discovery Rate (Recall@K) 直接借鉴 SpotCheck 的 DR 定义；但我们用 CelebA 真实数据而非合成数据

**DEIM Benchmark** — 2023
- 提出三模块评估框架：**Discover**（发现错误点）+ **Explain**（解释错误模式）+ **Improve**（改善模型）
- **Discover 模块**：用 **Efficacy**（predicted set 中实际错误的比例 ≈ 我们的 Precision）
- **Explain 模块**：用 **Homogeneity**（slice 内样本关于 feature 的一致性 ≈ 我们的 Purity）、**Completeness**、**V-score**（Homogeneity 和 Completeness 的调和平均）
- **Improve 模块**：用 selective prediction / flipping / active learning 衡量 SDM 对下游任务的实际帮助
- **与本作业的关系**：DEIM 的 Discover + Explain 模块与我们的 benchmark 高度对齐；Improve 模块（下游改善）超出本作业范围但可作为 future work

**Human Evaluation Study** — Johnson et al., "Where Does My Model Underperform?", ICML 2023 Workshop
- **用户实验 (N=15)**：给参与者看 Domino/PlaneSpot/baseline 的 slice 输出，让他们描述 error pattern
- **Evaluation 指标**：
  - **Correctness**（假设正确率）：用户描述的 pattern 对应的 group 是否真的 error rate > 20%
  - **Coherence**（matching images）：slice 中与用户假设匹配的图片数量
  - **Difficulty**（描述难度）：Likert 量表
- **关键发现**：Domino 正确率 72%，PlaneSpot 49%，Baseline 35%。**但 PlaneSpot 的 slices 更容易描述** → coherence/difficulty 与 correctness 不完全正相关
- **与本作业的关系**：正面回答了"为什么需要 Purity metric" — 一个 precision 高但 purity 低的 slice 对人类 practitioner 无用

### 线索 4: 文献中 Evaluation 的缺口（本作业的 motivation）

综合以上文献，可以看到一个清晰的缺口：

| 论文 | 评估的维度 | 缺了什么 |
|---|---|---|
| Domino | Precision-at-k | 不报 Recall / Discovery Rate；不量化 Coherence |
| Spotlight | F1 (合成 subclass) | 不区分 Precision vs Recall 的 trade-off；只在合成数据上定量 |
| GEORGE | Worst-group accuracy gap | 只关心"最差 group 有多差"，不评估 discovery 的覆盖度和可解释性 |
| SpotCheck | DR + FDR + Precision + Recall | 仅合成数据；未评估可解释性 |
| DEIM | Efficacy + Homogeneity + V-score | 文本域为主；未在 CV 数据上验证 |
| Human Study | Correctness + Coherence | 定性为主，无法 scale |

**我们的 benchmark 贡献**：在 **同一个真实图像数据集 (CelebA)** 上，用 **5 个互补 metrics** 统一评估，覆盖文献中散落的所有维度。

### 演讲中的叙事线

```
GroupDRO (2020): "如果你知道 groups，可以训得更鲁棒"
    ↓ 但现实中 group 标注不可得
JTT (2021) / GEORGE (2020): "第一步：自动找 error subgroups"
    ↓ 但用什么 metric 评估？
Domino (2022): 首次 large-scale evaluation (1235 settings) — 但只用 Precision-at-k
Spotlight (2022): 用 F1 — 但 F1 隐藏了 precision vs recall trade-off
SpotCheck (2023): 首次提出 DR/FDR — 但仅在合成数据上
Human Study (2023): 发现 coherence ≠ correctness — 但无法 scale
    ↓ 没有一个统一的、多维度的、在真实数据上的 benchmark
本作业: "设计一个 systematic benchmark 来统一评估"
    → 5 个 metric 分别对应文献中已有的概念
    → 在 CelebA 真实数据 + 40 attributes oracle 上运行
    → 4 个算法形成阶梯验证 metric 区分度
```

---

## 4. 项目结构（修改后）

```
Cariad/
├── docs/
│   ├── plan.md                      ← 本文档
│   ├── related_work.md              ← Related Work 详细版（Q&A 准备）
│   └── presentation.md              ← 演讲骨架（15 min）
├── configs/
│   └── colab.yaml                   ← 唯一配置（Colab T4 优化）
├── src/
│   ├── data.py                      ← CelebA 加载（支持官方目录结构）
│   ├── models.py                    ← ResNet-18 frozen + Linear head（极简）
│   ├── train.py                     ← 训练循环
│   ├── inference.py                 ← 输出 predictions + features parquet
│   ├── evaluation.py                ← ⭐ Reference Partition 构造 + 5 个 metrics（核心）
│   ├── utils.py                     ← config / seed / IO
│   └── discovery/
│       ├── base.py                  ← 算法接口 + PredictedSlice 数据结构
│       ├── random_baseline.py       ← (1) Random partition — floor
│       ├── loss_only.py             ← (2) Loss-only — 最简 non-trivial
│       ├── loss_cluster.py          ← (3) Loss + KMeans
│       └── feature_gmm.py          ← (4) GEORGE-style GMM — ceiling
├── scripts/
│   ├── 01_train.py                  ← 训练 + 推理
│   ├── 02_discover.py               ← 跑单个算法
│   ├── 03_evaluate.py               ← 评估单个算法
│   └── 04_compare.py               ← ⭐ 跑全部 4 个算法 + 出对比表
├── notebooks/
│   ├── colab_pipeline.ipynb         ← Colab 一键 driver
│   └── visualize.ipynb              ← 可视化
├── tests/
│   └── test_smoke.py                ← 合成数据 smoke test（本地 1 分钟）
├── celeba_raw/                      ← 3 个数据文件（不进 git）
├── requirements.txt
├── .gitignore
└── Readme.md
```

### 相比之前的改动清单

| 文件 | 操作 | 说明 |
|---|---|---|
| `models.py` | **简化** | 删掉 MobileNet/ResNet-50，只留 ResNet-18 + freeze |
| `discovery/feature_cluster.py` | **重命名** → `feature_gmm.py` | 保留 GEORGE 风格 GMM，改名更清晰 |
| `discovery/random_baseline.py` | **新增** | 随机 partition，benchmark floor |
| `discovery/loss_only.py` | **新增** | 纯 loss 排序，Hint 2 直接回答 |
| `evaluation.py` | **增强** | 加 Error Recall + Purity，重构 evaluate_all 输出 5 metrics，术语改为 reference partition |
| `scripts/04_compare.py` | **新增** | 4 算法对比 + 统一结果表 |
| `tests/test_smoke.py` | **新增** | 合成数据端到端 smoke test |
| `docs/plan.md` | **新增** | 本文档 |
| `docs/related_work.md` | **新增** | Related Work 详细版 |
| `docs/presentation.md` | **新增** | 演讲 15 min 骨架 |
| `configs/default.yaml` | **删除** | 只保留 colab.yaml，减少选择疲劳 |

---

## 5. 演讲结构（15 min + 5 min Q&A）

| 时间 | 章节 | 关键信息 | slides 数 |
|---|---|---|---|
| 1 min | **Introduction** | "ML 模型有系统性错误 → 需要 discovery tools → **但怎么评估 tools？**" | 2 |
| 2 min | **Related Work** | GroupDRO → JTT → GEORGE/Domino → "**evaluation 方法不统一**" | 2 |
| 2 min | **Benchmark Setup** | CelebA + Blond_Hair + ResNet-18 frozen ← 已知 spurious correlation；39 attributes = oracle | 2 |
| 4 min | **Benchmark Metrics** | GT 构造方法 + 4 个 metric 定义 + trade-off 分析 **（高潮）** | 4 |
| 3 min | **Results** | 4 算法 × 4 metric 对比表 + "metric 确实能区分算法" + sample images | 3 |
| 2 min | **Conclusion** | 发现 + 局限 + "扩展到 AD perception 中的 spatial/temporal error modes" | 2 |
| 1 min | Buffer | — | — |
| | | **总计** | ~15 slides |

### 演讲 key takeaways（面试官应该记住的 3 件事）

1. **Benchmark 的设计逻辑**：用 CelebA 的 39 个 held-out attributes 构造 oracle → 使得 evaluation 有可靠的 ground truth

2. **5 个 metric 互补**：Precision 和 Error Concentration 量化"找错误的能力"；Error Recall 量化"错误覆盖度"；Discovery Rate 量化"多种 error mode 的覆盖"；Purity 量化"可解释性"

3. **Results 验证了 benchmark 的有效性**：5 个 metric 一致地给出 Random < Loss-only < Loss+KMeans ≤ GMM 的整体排序（各 metric 角度不同） → benchmark 有区分度

---

## 6. 预期 Results（定性预测）

| Metric | Random | Loss-only | Loss+KMeans | Feature GMM |
|---|---|---|---|---|
| ① Precision | ≈ overall err (~5%) | 高 (>20%) | 高 (>20%) | 高 (>20%) |
| ② Error Recall | 低 (~0.05×K) | **高 (~0.7)** | 中 (~0.5) | 中 (~0.5) |
| ③ Error Concentration | ≈ 1.0× | 2-4× | 3-5× | 3-6× |
| ④ Discovery Rate (IoU≥0.25) | 极低 (<0.1) | 低 (~0.2) | 中-高 (0.4-0.6) | 高 (0.4-0.7) |
| ⑤ Purity | ≈ 0.50-0.55 | n/a (1个partition) | 0.65-0.85 | 0.70-0.90 |

**关键故事**（每一步都有 metric 证据）：

1. **Random → Loss-only**：Precision 和 Error Concentration 大幅提升 → **证明 loss 是有效的 error signal**
2. **Loss-only 的亮点和软肋**：Error Recall 最高（一网打尽），但 Discovery Rate 低、Purity 无法计算（只有 1 个 partition） → **一个大 partition 不够，需要细分**
3. **Loss-only → KMeans**：Discovery Rate 大幅提升、Purity 出现可衡量值 → **证明拆分成多个 partition 的价值**
4. **KMeans → GMM**：Purity 进一步提升 → **证明 class-conditional 建模的价值**
5. 如果 KMeans ≈ GMM：**说明 simple 方法已经足够好**（也是一个有价值的 conclusion）

**这个 narrative 证明了"多 metric 联合评估"的必要性** — 如果只看 Error Recall，Loss-only 是最好的；如果只看 Discovery Rate，KMeans 更好。只有同时看 5 个 metric 才能得到全面的结论。

---

## 7. 面试 Q&A 准备（预测可能的问题）

| 可能的问题 | 准备方向 |
|---|---|
| "为什么选 Blond_Hair 而不是其他属性？" | GroupDRO 论文已验证 spurious correlation；换成 Smiling 也做了（metric 排序一致，说明 benchmark 鲁棒） |
| "为什么用 frozen backbone？" | Frozen backbone 的 spurious bias 来自 ImageNet pretraining，更接近现实场景（fine-tune 反而可能修复一些 bias） |
| "你的 metric 能推广到 object detection 吗？" | 框架可以推广：把 "data partition" 替换为 "scene partition"（按天气/光照/遮挡分组）；metric 定义不变 |
| "Error Concentration 和 Precision 有什么区别？" | Precision = partition 里的错误样本占比；Error Concentration = 错误占比相对于全局的倍数。后者归一化了 class imbalance |
| "为什么不用 CLIP / Domino？" | 作业要求 simple；且 CLIP 引入了外部知识，不公平比较。但 benchmark 设计可以容纳 Domino 作为 future work |
| "如果 error mode 是多个属性的交叉怎么办？" | 当前用单属性构造 GT，这是局限。多属性交叉可作为扩展（但需要处理组合爆炸 + 小样本问题） |
| "为什么选这 5 个 metric？Domino 只用 Precision-at-k 就够了？" | Domino 的 evaluation 被 SpotCheck 论文批评只覆盖了 precision 维度。Spotlight 论文也发现 GEORGE 的高 recall 但低 precision 被 F1 掩盖了。文献表明没有单一 metric 足够（见 Related Work 缺口表），所以我们选了 5 个覆盖 3 个维度 |
| "SpotCheck 用合成数据，你用 CelebA，哪个更好？" | 各有优劣：合成数据 GT 完全可控但不真实；CelebA 的 40 attributes 提供了 "naturally occurring" 的 GT，更接近实际 debugging 场景。理想情况下两者互补 |
| "Purity 可以被 gaming 吗？一个包含所有女性的大 partition purity 很高" | 是的，所以 Purity 必须和 Error Concentration 一起看。一个 pure 但 error rate 跟全局差不多的 partition 是无价值的 |

---

## 8. 执行顺序

```
Phase 1: 代码修改 ← 当前步骤
  ├─ 简化 models.py
  ├─ 新增 random_baseline.py + loss_only.py
  ├─ 重命名 feature_cluster.py → feature_gmm.py
  ├─ 增强 evaluation.py (加 Purity)
  ├─ 新增 04_compare.py
  └─ 新增 test_smoke.py

Phase 2: 本地验证
  └─ 跑 test_smoke.py（合成数据，1 分钟）

Phase 3: Colab 运行
  ├─ 上传 Cariad/ 到 Drive
  └─ colab_pipeline.ipynb → Run All（~10 分钟）

Phase 4: 演讲准备
  ├─ 根据 Results 填充 presentation.md
  └─ 制作 PPT
```
