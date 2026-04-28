"""Generate a submission-style markdown summary from the latest benchmark run.

Usage:
    python scripts/05_generate_assignment_md.py --config configs/server.yaml
    python scripts/05_generate_assignment_md.py --config configs/server.yaml --split test

Expected inputs:
    outputs/<run_name>/comparison_<split>.json

Output:
    outputs/<run_name>/assignment_update_<split>.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/server.yaml")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    cfg = _load_yaml(args.config)
    run_dir = Path(cfg["paths"]["output_root"]) / cfg["run_name"]
    comparison_path = run_dir / f"comparison_{args.split}.json"
    if not comparison_path.exists():
        raise FileNotFoundError(
            f"Missing {comparison_path}. Run scripts/04_compare.py first."
        )

    comparison = _load_json(comparison_path)
    methods = comparison["methods"]
    details = comparison["details"]

    out_path = Path(args.out) if args.out else run_dir / f"assignment_update_{args.split}.md"
    out_path.write_text(
        _render_markdown(cfg, args.split, methods, details, run_dir),
        encoding="utf-8",
    )
    print(f"Wrote {out_path}")


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _render_markdown(
    cfg: dict[str, Any],
    split: str,
    methods: list[dict[str, Any]],
    details: dict[str, dict[str, Any]],
    run_dir: Path,
) -> str:
    target = cfg["data"]["target_attribute"]
    overall_error = next(iter(details.values()))["overall_error_rate"] if details else 0.0
    recall_k = int(
        next(iter(details.values())).get(
            "recall_topk_slices",
            cfg.get("evaluation", {}).get("recall_topk_slices", 3),
        )
        if details else cfg.get("evaluation", {}).get("recall_topk_slices", 3)
    )
    recall_col = f"Recall@{recall_k}"
    df = pd.DataFrame(methods)

    lines: list[str] = [
        f"# Assignment Update: {cfg['run_name']} ({split})",
        "",
        "## 1. Assignment 核心理解",
        "",
        "### 1.1 当前答案聚焦",
        "",
        "- 当前实现把作业的重点放在 benchmark design，而不是更强的 classifier 或新 discovery 算法。",
        "- discovery 阶段只使用图像、目标标签和训练后分类器的输出/特征；CelebA 细粒度属性只在 evaluation 阶段使用。",
        "- reference mode 定义为完整 attribute subgroup，不再把 group 先裁成 error-only subset。",
        "",
        "### 1.2 当前交付内容",
        "",
        f"- 目标任务：CelebA / `{target}` binary classification。",
        f"- 运行目录：`{run_dir.as_posix()}`。",
        f"- 当前 split：`{split}`，整体 error rate = **{overall_error:.4f}**。",
        "- 已导出 comparison json/md、各方法 predicted slices 和详细 report。",
        "",
        "## 2. 技术方案",
        "",
        "### 2.1 Classifier",
        "",
        "- 模型：frozen pretrained ResNet-18 + 2-class linear head。",
        "- 目的：稳定地产生系统性错误，供 discovery benchmark 评估，而不是追求最优精度。",
        "",
        "### 2.2 Discovery 算法",
        "",
        "- `random`：sanity-check floor。",
        "- `loss_only`：最简单 non-trivial baseline，输出一个大 error slice。",
        "- `loss_cluster`：高 loss 样本 + feature clustering，用来测试 mode splitting 能力。",
        "- `feature_gmm`：class-conditional GMM，作为更强但更复杂的 ceiling-style baseline。",
        "",
        "### 2.3 Evaluation 设计（最新版）",
        "",
        "- Reference partition：完整 attribute subgroup，记录 `group_size / n_errors / error_rate / error_lift`。",
        f"- Headline metrics：mean precision、union precision、{recall_col}、mean error concentration、discovery rate、mean attribute lift。",
        "- 诊断指标：best-slice recall，用来识别只输出一个大 partition 的方法。",
        "- 可解释性：对每个 predicted slice 导出 top attributes，报告 partition share vs population share。",
        "",
        "## 3. Related Work（精简版）",
        "",
        "### 线索 1: Group robustness",
        "",
        "- GroupDRO / JTT 假设 subgroup 已知，关注训练时的鲁棒优化，不直接解决未知 error mode discovery。",
        "",
        "### 线索 2: Slice discovery",
        "",
        "- GEORGE / Domino / Spotlight 关注自动发现系统性失败子群体，但各自 evaluation 指标并不统一。",
        "",
        "### 线索 3: 为什么这个 benchmark 必要",
        "",
        "- 单看 hardest examples 会高估方法价值；benchmark 需要同时评估错误密度、覆盖度、mode recovery 和可解释性。",
        "",
        "## 4. 项目结构（当前可交付）",
        "",
        "- `scripts/01_train.py`：训练 classifier 并导出 per-sample predictions/features。",
        "- `scripts/04_compare.py`：一次性比较多种 discovery 方法。",
        "- `scripts/03_evaluate.py`：导出单方法详细 report 和 slice interpretation。",
        "- `scripts/05_generate_assignment_md.py`：根据最新 run 自动生成本 markdown 总结。",
        "- `docs/slide_outline.md`：slide 结构框架。",
        "",
        "## 5. 演讲结构（建议版）",
        "",
        "1. Problem setup: 什么是 error mode discovery，为什么 classifier accuracy 不够。",
        "2. Dataset + classifier: 为什么选 CelebA / Blond_Hair。",
        "3. Discovery ladder: random -> loss_only -> loss_cluster -> feature_gmm。",
        "4. Benchmark design: reference subgroup 定义和 metric bundle。",
        "5. Results table: 不同方法在各指标上的 trade-off。",
        "6. Qualitative case studies: top predicted slices 的 attribute explanation。",
        "7. Limitations: single dataset、single target、attribute-based oracle 的局限。",
        "8. Conclusion: benchmark 的价值和当前最可信的结论。",
        "",
        "## 6. 最新 Results",
        "",
        "### 6.1 Comparison table",
        "",
        df.to_markdown(index=False, floatfmt=".3f"),
        "",
        "### 6.2 Metric winners",
        "",
    ]

    winners = _metric_winners(df)
    for metric_name, method in winners:
        value = df.loc[df["Method"] == method, metric_name].iloc[0]
        lines.append(f"- `{metric_name}` 最优：**{method}** ({value:.3f})")

    lines += [
        "",
        "### 6.3 Method-wise interpretation",
        "",
    ]

    ordered_methods = [row["Method"] for row in methods]
    for method in ordered_methods:
        info = details[method]
        lines.append(f"#### {method}")
        lines.append(
            "- "
            f"mean precision={info['precision']:.3f}, "
            f"union precision={info['union_precision']:.3f}, "
            f"{recall_col.lower()}={info['topk_union_error_recall']:.3f}, "
            f"full union recall={info['full_union_error_recall']:.3f}, "
            f"error concentration={info['mean_error_concentration']:.2f}x, "
            f"DR@0.25={info['discovery_rate_iou25']:.3f}, "
            f"attribute lift={info['mean_attribute_lift']:.3f}."
        )
        top_slices = info.get("per_predicted_partition", [])[:3]
        if not top_slices:
            lines.append("- No predicted slices exported.")
            lines.append("")
            continue
        for sl in top_slices:
            attrs = sl.get("top_attributes", [])
            if attrs:
                attr_text = "; ".join(
                    f"{a['attribute']}={a['value']} "
                    f"(share={a['partition_share']:.2f}, pop={a['population_share']:.2f}, lift={a['lift']:.2f})"
                    for a in attrs[:2]
                )
            else:
                attr_text = "no attribute summary"
            lines.append(
                "- "
                f"slice {sl['rank']}: size={sl['size']}, prec={sl['precision']:.3f}, "
                f"recall={sl['error_recall']:.3f}, err_conc={sl['error_concentration']:.2f}x, "
                f"best_ref={sl.get('best_matching_ref') or '--'}, group_iou={sl['best_ref_iou']:.3f}; "
                f"{attr_text}"
            )
        lines.append("")

    lines += [
        "### 6.4 当前结论",
        "",
        f"- 如果 `loss_only` 的 {recall_col} 明显最高，说明 loss 本身就是强 error signal，但这不等于发现了多个 distinct modes。",
        "- 如果 `loss_cluster` 或 `feature_gmm` 在 discovery rate / attribute lift 更强，说明 partition refinement 带来了更好的 mode separation 或可解释性。",
        "- 如果复杂方法没有优于 `loss_only`，结论应该写成 benchmark 揭示了 trade-off，而不是强行宣称复杂方法更好。",
        "",
        "## 7. 面试 Q&A 准备",
        "",
        "- 为什么 reference 要改成完整 subgroup，而不是 error-only subset？",
        f"- 为什么 {recall_col} 比 full-union recall 更适合多 partition 方法？",
        "- 为什么 attribute lift 要排除 target attribute？",
        "- 当前结果是在验证 error detector，还是在验证真正的 mode discovery？",
        "- 如果复杂方法没有赢，你如何解释 benchmark 的价值？",
        "",
        "## 8. 下一步执行顺序",
        "",
        "1. 用最终配置重跑 `01_train -> 04_compare -> 03_evaluate`。",
        "2. 运行 `05_generate_assignment_md.py` 导出最新总结。",
        "3. 从 detailed report 和可视化里挑 2-3 个最强 error slices，补到 slides。",
        "4. 再根据 `docs/slide_outline.md` 做最终 presentation。",
        "",
    ]
    return "\n".join(lines)


def _metric_winners(df: pd.DataFrame) -> list[tuple[str, str]]:
    preferred_metrics = [
        "Mean Prec",
        "Union Prec",
        recall_col,
        "Best Slice Recall",
        "Err Conc",
        "DR @.25",
        "DR @.50",
        "Attr Lift",
    ]
    winners: list[tuple[str, str]] = []
    for metric in preferred_metrics:
        best_idx = df[metric].astype(float).idxmax()
        winners.append((metric, str(df.loc[best_idx, "Method"])))
    return winners


if __name__ == "__main__":
    main()
