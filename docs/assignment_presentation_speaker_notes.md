# Speaker Notes: `assignment_presentation.tex`

## Slide 1. Title

**核心句**

这份工作的主贡献不是提出一个新的分类器，而是设计一个 benchmark，去判断 error mode discovery 方法到底有没有找到“有用的错误模式”。

**讲述提纲**

- 开场先说明任务背景：输入是一个已经训练好的 classifier，问题是怎么评估 discovery tool 的质量。
- 强调这份作业的重点不是继续追求更高 accuracy，而是把“发现了什么类型的失败”量化出来。
- 一句话先给结论：好的 benchmark 不只奖励“找到了很多错误样本”，还要区分 error harvesting、mode separation、subgroup overlap 和 interpretability。

**过渡句**

下面我先定义这里的 error mode，以及这个 assignment 真正要回答的问题。

---

## Slide 2. 1. Introduction

**核心句**

高平均准确率并不代表模型没有系统性失败；我们真正关心的是 coherent subgroup 上的稳定错误。

**讲述提纲**

- 先定义 error mode：它不是单个 bad case，而是一类系统性的、可被人理解的失败子群。
- 说明 assignment 的关键约束：discovery 阶段不能使用 CelebA 的 fine-grained attributes。
- 所以真正的问题不是“怎么发明更复杂的方法”，而是“如果算法输出了一组 partitions，我怎么判断这些 partitions 有没有价值”。
- 点出为什么 accuracy 不够：一个模型整体 accuracy 很高，依然可能在某些有意义的人群或属性子群上持续出错。

**过渡句**

有了这个问题定义之后，下一步就是把它放回已有文献里，看现有工作解决了什么、还缺什么。

---

## Slide 3. 2. Related Work

**核心句**

现有工作可以分成 robustness、slice discovery、evaluation 三条线索；真正缺的是把它们整合成一个 real-data benchmark。

**讲述提纲**

- 第一类是 group robustness，例如 GroupDRO、JTT。它们说明 subgroup failure 很重要，但通常默认 group 已知。
- 第二类是 slice discovery，例如 GEORGE、Domino、Spotlight。它们更接近我的问题，因为目标是自动发现 underperforming slices。
- 第三类是 evaluation-oriented work，例如 SpotCheck / PlaneSpot，以及一些 human evaluation work。它们提醒我们 precision 之外还要看 recall、overlap、coherence。
- 真正的 gap 不在于再造一个算法，而在于缺少一个统一 protocol，在真实图像数据上同时评估这些不同维度。

**过渡句**

基于这个 gap，我的切入点不是发明新算法，而是把 benchmark protocol 设计清楚。

---

## Slide 4. 3. Benchmark Design: Protocol

**核心句**

benchmark 的关键不是只定义 metric，而是先定义 discovery 可以看什么、evaluation 可以看什么。

**讲述提纲**

- discovery 阶段只能看到图像、目标标签，以及模型导出的 loss 或 feature。
- CelebA 的 held-out attributes 只在 evaluation 阶段使用。
- reference groups 用的是 full attribute-defined subgroups，而不是 error-only subsets。
- 当前 reference construction 是单属性、top-10 worst groups、minimum size 50、minimum error count 5。
- 这套 protocol 的目的，是让 discovery 不能偷看“答案”，同时又让 evaluation 能检验 recovered slices 是否真的像 subgroup。

**过渡句**

讲完 protocol 之后，我再补充 benchmark 里几个最关键的 design choices。

---

## Slide 5. 3. Benchmark Design: Design Choices

**核心句**

这些 design choices 的共同目标，是让 benchmark 既公平、又可解释、又可稳定比较。

**讲述提纲**

- 为什么用 full subgroup reference：因为我们要评估的是 underperforming subgroup，不只是与错误样本集合的重合。
- 为什么 discovery 不能看 attributes：因为否则 benchmark 会失去 fairness。
- 为什么先用 single-attribute references：因为更 tractable，也更容易解释。
- 为什么用 top-K reference groups：因为比硬阈值更稳定，也更方便跨方法比较。
- 这里可以强调一句：benchmark 不是单纯的 metric bundle，而是一整套 protocol。

**过渡句**

有了 benchmark 之后，下面进入实验 setup：数据、classifier 和 discovery baselines。

---

## Slide 6. 4. Setup: Dataset and Classifier

**核心句**

我故意用了一个简单但会产生稳定 subgroup failures 的 classifier，因为 benchmark 需要的是可分析的 failure profile，而不是 SOTA accuracy。

**讲述提纲**

- 数据集是 CelebA，目标任务是 `Blond_Hair` 二分类。
- 当前 validation error rate 是 0.0679，也就是大约 93.2% accuracy。
- 模型是 frozen pretrained ResNet-18 加一个 linear binary head。
- 这里要主动解释为什么模型这么简单：这份作业不是比模型性能，而是需要一个会稳定出错、且方便分析的 classifier。

**过渡句**

在这个 classifier 之上，我安排了一个从弱到强的 discovery 方法梯度，用来测试 benchmark 的区分力。

---

## Slide 7. 4. Setup: Discovery and Evaluation

**核心句**

这些方法不是为了证明谁最强，而是为了测试 benchmark 是否真的能区分不同 discovery behavior。

**讲述提纲**

- `random` 是 sanity-check floor；如果 random 都高分，说明 metric 有问题。
- `loss_only` 是最简单的 non-trivial baseline，本质上是一个高 loss bucket。
- `loss_cluster` 在高 loss 区域内继续按 feature 做 clustering，用来测试 mode separation。
- `feature_gmm` 是更结构化的 baseline，用来测试 subgroup-style recovery。
- 这里顺手澄清：`feature_gmm` 用的是 task label `Blond_Hair` 做 class-conditional modeling，不是用 CelebA 的 40 个 held-out attributes。
- evaluation 侧用 top-10 reference groups，并加 minimum size 和 minimum error count 约束，避免极小 group 主导结果。

**过渡句**

有了 setup 之后，最关键的问题就是：到底用什么指标，才能避免“一分定生死”的误判。

---

## Slide 8. 5. Metrics: Error-Finding Metrics

**核心句**

第一页 metrics 对应的是后面结果表里“找错能力”的指标：它们回答的是 discovered slices 能不能高效帮我们找回模型错误。

**讲述提纲**

- 先说明符号：\(E\) 表示全部错误样本，\(p_i\) 表示某个 discovered slice，\(p_{(i)}\) 表示按分数排序后的第 \(i\) 个 slice。
- `Union Precision` 的公式是错误样本与所有 slice 并集的交集，除以这个并集的大小。它衡量的是合并后的 review pool 值不值得看。
- `Recall@K` 的公式是前 K 个 ranked slices 覆盖的错误数，占全部错误的比例。这里结果页会具体报告 `@1`、`@3`、`@5`。
- `Best-Slice Recall` 是对单个 slice 的错误覆盖率取最大值。它衡量的是是否存在一个特别强、特别大的 slice。
- 这一页最重要的解释是：这些指标都偏向 error-finding utility，也就是“快速找到错样本”的能力。

**过渡句**

但只会抓错还不够，下一页的指标才说明这些 slices 有没有结构、能不能解释。

---

## Slide 9. 5. Metrics: Recovery and Interpretation Metrics

**核心句**

第二页 metrics 对应的是后面结果表里“结构恢复和可解释性”的指标：它们回答的是这些 slices 像不像真实 subgroup，以及是否有语义解释。

**讲述提纲**

- 先说明符号：\(r\) 是整体 error rate，\(G\) 是 reference groups，\(A\) 是 held-out attribute，\(\tau\) 是 IoU threshold。
- `Mean Error Concentration` 把每个 slice 的错误率除以整体错误率，再取平均。它衡量 discovered slices 是否比总体明显更 error-dense。
- `Discovery Rate@\tau` 看 reference groups 里有多少被某个 predicted slice 以足够高的 IoU 命中。结果页会具体报告 `@0.25` 和 `@0.50`。
- `Mean Attribute Lift` 看每个 slice 在某个属性上的富集程度相对总体提升了多少，再取平均。它衡量 interpretability。
- 这一页要收束成一句话：这些指标不是看“抓了多少错”，而是看“抓到的东西有没有 subgroup structure，能不能解释给人听”。

**过渡句**

有了这个口径之后，再看主结果表，trade-off 就会清楚很多。

---

## Slide 10. 6. Results: Main Quantitative Results

**核心句**

结果说明 benchmark 是有区分力的：`loss_only` 强在 recall，`loss_cluster` 强在 purity，`feature_gmm` 强在 subgroup overlap 和 interpretability。

**讲述提纲**

- `loss_only` 的 `Recall@1/3/5` 全是 1.000，说明如果目标只是快速抓错，它非常强。
- 但它的 `Discovery Rate` 是 0，说明它更像一个大 hard-example bucket，而不是 mode discovery。
- `loss_cluster` 在 `Union precision`、`Mean error concentration` 这一类指标上更强，说明它更擅长找到小而纯的 failure pockets。
- `feature_gmm` 的 recall 不如 `loss_only`，但 `DR@0.25` 和 `Attribute Lift` 最强，说明它更接近 coarse subgroup recovery。
- `random` 基本就是地板线，这证明 benchmark 没有把 trivial partitioning 误判成有效结果。
- 最后用一句话收束：没有一个方法赢下所有指标，所以不能只看一个总分。

**过渡句**

为了把这个 trade-off 讲得更直观，下一部分我先看 recall curves，再看具体 slice。

---

## Slide 11. 6. Results: Recall Curves by Method (1/2)

**核心句**

前两张曲线对比的是 floor baseline 和极端 error harvesting。

**讲述提纲**

- `random` 的曲线几乎线性缓慢上升，说明它没有 early advantage。
- `loss_only` 在 rank-1 就到 1.0，说明一个大 hard-example bucket 就已经抓住了几乎全部错误。
- 这一页最重要的点是：同样是“能覆盖错误”，不同方法覆盖错误的方式完全不同。

**过渡句**

下一页我再看另外两种更结构化的方法，它们怎样在 recall 和 structure 之间做折中。

---

## Slide 12. 6. Results: Recall Curves by Method (2/2)

**核心句**

`loss_cluster` 和 `feature_gmm` 都不是一把抓，而是用不同方式把错误分布到多个 slices 里。

**讲述提纲**

- `loss_cluster` 的 recall 是逐步累积上来的，这说明它把错误拆成了多个小而纯的 pockets。
- `feature_gmm` 的前期 recall 高于 `loss_cluster`，而且在更少 rank 下接近 full coverage，说明它的 slices 更 broad。
- 所以这两条曲线可以理解为两种 trade-off：`loss_cluster` 偏 sharp pocket discovery，`feature_gmm` 偏 subgroup-style coverage。

**过渡句**

曲线说明了行为差异，下面再看具体 slice 长什么样。

---

## Slide 13. 6. Results: Qualitative Error Modes

**核心句**

定性结果和定量结果是一致的：`loss_cluster` 找到的是更小、更纯的 pocket；`feature_gmm` 找到的是更宽、更像完整 subgroup 的 slice。

**讲述提纲**

- `loss_cluster` 的 slice 0 size 很小，但 precision 和 error concentration 很高，典型地像一个尖锐的 failure pocket。
- 它与 `Blurry=1` 之类的 reference 更接近，也有比较明显的属性富集。
- `loss_cluster` 的 slice 2 更像一个带语义结构的局部模式，例如与 `Wavy_Hair=1`、`Male=0` 等属性更相关。
- `feature_gmm` 的 slice 0 则明显更大、纯度更低，但更像一个 broader subgroup，例如接近 `Male=0`。
- 所以 qualitative 结果支撑了 quantitative 结果，而不是相互矛盾。

**过渡句**

最后我不讲 future work，而是客观说明这个 benchmark 目前的限制，再给出结论。

---

## Slide 14. 7. Limitations

**核心句**

这一页的目的是客观说明当前 benchmark 的边界，而不是继续展开新的扩展方向。

**讲述提纲**

- 第一，当前实证范围还比较窄：只在 `CelebA + Blond_Hair + val` 上验证。
- 第二，reference groups 只是 proxy：attribute-defined groups 很有用，但不是完美的 error-mode oracle。
- 第三，single-attribute references 虽然可解释，但会漏掉 multi-factor failure modes。
- 第四，`DR@0.50 = 0` 说明在严格标准下，当前方法对 reference subgroup 的恢复仍然偏弱。
- 最后收束一句：这个 benchmark 已经有用，但还应该被理解为 informative proxy，而不是完整真值。

**过渡句**

基于这些边界，最后我总结一下当前结果真正支持的结论，以及构造这个 benchmark 的关键点。

---

## Slide 15. 8. Conclusion

**核心句**

当前最稳妥的结论不是“谁最好”，而是这个 benchmark 已经能把不同 discovery behaviors 清楚地区分开。

**讲述提纲**

- 第一，当前结果支持 benchmark 作为 comparison tool 是有效的：它能分开 high-recall harvesting、high-purity pocket discovery 和 coarse subgroup recovery。
- 第二，没有单一全局赢家，这恰恰说明 multi-metric evaluation 是必要的。
- 第三，构造这个 benchmark 的关键点有四个：
- 在 discovery 阶段隐藏 fine-grained attributes，保证 fairness。
- 在 evaluation 阶段用 held-out attributes 构造 full subgroup references，而不是 error-only sets。
- 用互补指标把 error-finding utility、subgroup recovery 和 interpretability 拆开。
- 选一组 discovery behavior 明显不同的方法，验证 benchmark 是否真的有区分力。
- 最后要客观地说：当前证据说明这个 benchmark 在这个任务上是有用的，但还不是普适结论。

**收尾句**

这份工作的主贡献不是更强的 classifier，而是一个能把不同 error-mode discovery behavior 看清楚、讲清楚的 benchmark。

---

## Slide 16. 9. Q&A / Backup

**核心句**

答辩时如果被追问，就尽量把回答拉回 benchmark fairness、review budget 和 interpretability 这三条主线。

**答题骨架**

- 为什么用 full-group reference，而不是 error-only reference？
  因为我们要评估的是 underperforming subgroup，不只是与错误样本集合的重合。
- 为什么强调 Recall@K，而不是 full-union recall？
  因为 full-union recall 很容易饱和，Recall@K 更贴近真实人工 review 预算。
- 为什么 interpretability 里要排除 target attribute？
  因为否则容易变成 label leakage，解释性会被虚高。
- 如果 `loss_only` 的 recall 最好，为什么还需要 clustering 方法？
  因为 `loss_only` 更像一个大 hard-example bucket；clustering 的价值在于 mode separation 和更强的结构化解释。

**结束方式**

- 如果老师追问“谁最好”，就回答：没有全局赢家，正是 benchmark 把不同 discovery behavior 分开了。
- 如果老师追问 benchmark 的局限，就主动承认 attribute-based references 是 proxy，但强调这已经比没有统一协议的评估更进一步。
