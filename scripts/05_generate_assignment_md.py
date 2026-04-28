"""Generate a submission-style markdown summary from the latest benchmark run.

Usage:
    python scripts/05_generate_assignment_md.py --config configs/server.yaml
    python scripts/05_generate_assignment_md.py --config configs/server.yaml --split test

Expected inputs:
    outputs/<run_name>/comparison_<split>.json
    outputs/<run_name>/robustness_<split>.json   # optional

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
    robustness_path = run_dir / f"robustness_{args.split}.json"
    if not comparison_path.exists():
        raise FileNotFoundError(
            f"Missing {comparison_path}. Run scripts/04_compare.py first."
        )

    comparison = _load_json(comparison_path)
    methods = comparison["methods"]
    details = comparison["details"]
    robustness = _load_json(robustness_path) if robustness_path.exists() else None

    out_path = Path(args.out) if args.out else run_dir / f"assignment_update_{args.split}.md"
    out_path.write_text(
        _render_markdown(cfg, args.split, methods, details, run_dir, robustness),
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
    robustness: dict[str, Any] | None,
) -> str:
    target = cfg["data"]["target_attribute"]
    overall_error = next(iter(details.values()))["overall_error_rate"] if details else 0.0
    df = pd.DataFrame(methods)
    recall_cols = [col for col in df.columns if col.startswith("Recall@")]
    winners = _metric_winners(df, recall_cols)
    winning_methods = sorted({method for _metric, method in winners})
    curve_path = run_dir / f"cumulative_recall_{split}.png"

    lines: list[str] = [
        f"# Assignment Update: {cfg['run_name']} ({split})",
        "",
        "## 1. 核心任务理解",
        "",
        "- 这份作业的重点是 benchmark design，不是发明一个更强的 discovery algorithm。",
        "- discovery 阶段不能使用 CelebA 细粒度属性；evaluation 阶段才允许用属性来定义 reference subgroups。",
        "- benchmark 需要区分三类能力：找错样本、拆分 distinct modes、给出可解释的错误群体。",
        "",
        "## 2. 当前实验设置",
        "",
        f"- 数据集：CelebA，目标任务：`{target}` 二分类。",
        "- classifier：frozen pretrained ResNet-18 + linear head。",
        "- discovery ladder：`random` -> `loss_only` -> `loss_cluster` -> `feature_gmm`。",
        f"- 当前 split：`{split}`，整体 error rate = **{overall_error:.4f}**。",
        f"- 输出目录：`{run_dir.as_posix()}`。",
        "",
        "## 3. Related Work 与本 benchmark 的改动",
        "",
        "- `GroupDRO` / `JTT`：默认 subgroup 已知，重点是训练时的鲁棒优化，不直接解决未知 error mode discovery。",
        "- `GEORGE` / `Domino` / `Spotlight`：关注自动发现 failure slices，但不同论文的 evaluation 口径并不统一。",
        "- 本 benchmark 的改动有三点：",
        "  1. reference mode 用完整 attribute subgroup，而不是 error-only subset。",
        "  2. 用 multi-metric bundle 同时评估 concentration、budgeted recall、subgroup overlap 和 interpretability。",
        "  3. 把 `full union recall` 降为 diagnostic only，避免它因为覆盖全集而失效。",
        "",
        "## 4. Metric interpretation",
        "",
        "| Metric | 测什么 | 更偏好什么行为 | 局限性 |",
        "|:---|:---|:---|:---|",
        "| Mean Prec | 单个 slice 是否错误密度高 | 小而纯的 error pocket | 不保证覆盖率 |",
        "| Union Prec | 合并后的 review pool 是否高错误密度 | 集中式 error review | 会掩盖 slice 内部差异 |",
    ]
    for col in recall_cols:
        lines.append(
            f"| {col} | 固定 review budget 下能覆盖多少错误 | 排名前几的 slice 很有用的方法 | 依赖 slice ranking 和 K 的选择 |"
        )
    lines += [
        "| Best Slice Recall | 单个最强 slice 能覆盖多少错误 | 一个大 hard-example bucket | 不能证明发现了多个 mode |",
        "| Err Conc | slice 的错误率相对总体放大了多少 | 尖锐的 failure pocket | 会偏好很小的纯 slice |",
        "| DR @.25 / DR @.50 | 是否与 attribute-defined reference group 重叠 | 粗粒度 subgroup recovery | 依赖 oracle subgroup 的粒度和 IoU 阈值 |",
        "| Attr Lift | slice 是否有人类可解释的属性富集 | 语义一致的 slice | 不保证错误密度高 |",
        "| Full union recall | 把所有 slice 全并起来还能覆盖多少错误 | 覆盖大范围样本的方法 | **diagnostic only**，容易饱和 |",
        "",
        "## 5. Main results",
        "",
        df.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    if curve_path.exists():
        lines += [
            "### 5.1 Cumulative recall-by-rank",
            "",
            f"![Cumulative recall by rank]({curve_path.name})",
            "",
        ]

    lines += [
        "### 5.2 Metric winners",
        "",
    ]
    for metric_name, method in winners:
        value = float(df.loc[df["Method"] == method, metric_name].iloc[0])
        lines.append(f"- `{metric_name}` 最优：**{method}** ({value:.3f})")

    lines += [
        "",
        "### 5.3 为什么必须 multi-metric evaluation",
        "",
        f"- 不同 metric 的 winner 不一致：当前共有 **{len(winning_methods)}** 个不同方法至少赢了一个核心指标：{', '.join(f'`{m}`' for m in winning_methods)}。",
        "- 这说明 benchmark 不能只报一个总分，否则会把“找错样本”和“发现 error modes”混在一起。",
        "- 当前结果更合理的解读是：不同方法在 concentration、budgeted recall、subgroup overlap、interpretability 上各有 trade-off。",
        "",
        "## 6. Method-wise reading",
        "",
    ]

    for method in [row["Method"] for row in methods]:
        info = details[method]
        lines.append(f"### {method}")
        recall_text = ", ".join(
            f"{col.lower()}={float(info.get('recall_at_k', {}).get(col.split('@', 1)[1], 0.0)):.3f}"
            for col in recall_cols
        )
        lines.append(
            "- "
            f"mean precision={info['precision']:.3f}, union precision={info['union_precision']:.3f}, "
            f"{recall_text}, best-slice recall={info['best_slice_error_recall']:.3f}, "
            f"error concentration={info['mean_error_concentration']:.2f}x, "
            f"DR@0.25={info['discovery_rate_iou25']:.3f}, DR@0.50={info['discovery_rate_iou50']:.3f}, "
            f"attribute lift={info['mean_attribute_lift']:.3f}, "
            f"full union recall (diagnostic only)={info['full_union_error_recall']:.3f}."
        )
        top_slices = info.get("per_predicted_partition", [])[:3]
        if not top_slices:
            lines.append("- No predicted slices exported.")
            lines.append("")
            continue
        for sl in top_slices:
            attrs = sl.get("top_attributes", [])
            attr_text = (
                "; ".join(
                    f"{a['attribute']}={a['value']} "
                    f"(share={a['partition_share']:.2f}, pop={a['population_share']:.2f}, lift={a['lift']:.2f})"
                    for a in attrs[:2]
                )
                if attrs else "no attribute summary"
            )
            lines.append(
                "- "
                f"slice {sl['rank']}: size={sl['size']}, prec={sl['precision']:.3f}, "
                f"recall={sl['error_recall']:.3f}, err_conc={sl['error_concentration']:.2f}x, "
                f"best_ref={sl.get('best_matching_ref') or '--'}, group_iou={sl['best_ref_iou']:.3f}; "
                f"{attr_text}"
            )
        lines.append("")

    lines += _render_robustness_section(robustness, recall_cols)
    lines += [
        "## 8. 当前最稳的结论",
        "",
        "- benchmark 现在已经能区分 error concentration、budgeted recall、reference overlap 和 interpretability 四种不同能力。",
        "- `Recall@K` 比旧的 full-union recall 更适合真实 triage 场景，也更有区分度。",
        "- 如果复杂方法没有在所有指标上都赢，不应该把结论写成“复杂方法没用”；更合理的结论是 benchmark 揭示了不同 discovery behavior 的 trade-off。",
        "",
        "## 9. 下一步",
        "",
        "1. 跑 `scripts/04_compare.py` 生成主结果。",
        "2. 跑 `scripts/06_robustness_check.py` 补最小鲁棒性实验。",
        "3. 跑 `scripts/05_generate_assignment_md.py` 导出最新版总结。",
        "4. 基于 `comparison_<split>.md`、`robustness_<split>.md` 和 `docs/slide_outline.md` 做最后 slides。",
        "",
    ]
    return "\n".join(lines)


def _metric_winners(df: pd.DataFrame, recall_cols: list[str]) -> list[tuple[str, str]]:
    preferred_metrics = [
        "Mean Prec",
        "Union Prec",
        *recall_cols,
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


def _render_robustness_section(
    robustness: dict[str, Any] | None,
    recall_cols: list[str],
) -> list[str]:
    if not robustness:
        return [
            "## 7. Robustness check",
            "",
            "- 还没有生成 `robustness_<split>.json`；运行 `scripts/06_robustness_check.py` 后这里会自动补齐。",
            "",
        ]

    rows = robustness.get("rows", [])
    if not rows:
        return [
            "## 7. Robustness check",
            "",
            "- robustness 文件存在，但没有可展示的结果。",
            "",
        ]

    df = pd.DataFrame(rows)
    keep_cols = ["Setting Group", "Method", "Overrides", *recall_cols, "Mean Prec", "Err Conc", "DR @.25", "Attr Lift"]
    keep_cols = [col for col in keep_cols if col in df.columns]

    lines = [
        "## 7. Robustness check",
        "",
        "- 目的不是调优算法，而是验证 benchmark 结论不是某个单一超参偶然造成的。",
        "- 采用 one-factor-at-a-time sweep：loss budget、num_slices、GMM components。",
        "",
        df[keep_cols].to_markdown(index=False, floatfmt=".3f"),
        "",
    ]

    summary = robustness.get("summary", {})
    if summary:
        lines.append("### 7.1 Summary")
        lines.append("")
        for item in summary.get("bullets", []):
            lines.append(f"- {item}")
        lines.append("")
    return lines


if __name__ == "__main__":
    main()
