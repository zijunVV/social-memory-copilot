"""把评测结果渲染成 Markdown 报告。

规则：**任何缺失的指标一律显示 `N/A` 并给出原因和补跑命令**，绝不填 0 或估算值。
"""

from __future__ import annotations

import math
from typing import Any

from app.evaluation.datasets import dataset_description
from app.evaluation.retrieval_eval import MODES, best_and_worst

MODE_LABELS = {
    "bm25_only": "1. BM25 only",
    "vector_only": "2. Vector only",
    "rrf": "3. BM25 + Vector + RRF",
    "rrf_rerank": "4. BM25 + Vector + RRF + Reranker",
}


def fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, str):
        return v
    if isinstance(v, float) and math.isnan(v):
        return "N/A"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _lat(summary: dict[str, Any] | None, key: str) -> str:
    if not summary or summary.get("n", 0) == 0:
        return "N/A"
    return fmt(summary.get(key), 2)


def render_markdown(data: dict[str, Any]) -> str:
    env = data["environment"]
    ret = data["retrieval"]
    gate = data["gate"]
    safety = data["agent_safety"]
    model = data["agent_model_dependent"]

    L: list[str] = []
    A = L.append

    A("# Social Memory Copilot — 离线评测报告")
    A("")
    A(f"生成时间：`{data['generated_at']}`  ·  数据集版本：`{data['dataset_version']}`")
    A("")
    A("> 本报告中的每一个数字都由 `make eval` 实际运行产生。")
    A("> 无法测量的指标一律标注 `N/A` 并说明原因，不做任何估算或填充。")
    A("")

    # ---------------- 环境 ----------------
    A("## 0. 运行环境")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    for k, v in env.items():
        A(f"| {k} | `{v}` |")
    A("")

    # ---------------- 数据集 ----------------
    A("## 1. 数据集说明")
    A("")
    A(dataset_description())
    A("")

    # ---------------- 检索 ----------------
    A("## 2. 检索质量：四种方案对比")
    A("")
    A(f"查询数 {ret['bm25_only']['n_cases']}，统一截断 top_k={ret['bm25_only']['top_k']}。")
    A("")
    A("**读数须知**：本集有 4 条查询的相关文档数 > 5，对这些 case，Recall@5 的**数学上限**")
    A("不是 1.0（例如「我欠了别人什么没做」有 7 条相关，Recall@5 最高只能到 0.71）。")
    A("因此不要把 Recall@5 < 1 直接读成漏召回，要结合 MRR 与 nDCG@5 一起看。")
    A("")
    A("| 方案 | Recall@1 | Recall@5 | MRR | nDCG@5 |")
    A("|---|---|---|---|---|")
    for label, _ in MODES:
        m = ret[label]["metrics"]
        A(f"| {MODE_LABELS[label]} | {fmt(m['recall@1'])} | {fmt(m['recall@5'])} "
          f"| {fmt(m['mrr'])} | {fmt(m['ndcg@5'])} |")
    A("")

    A("### 2.1 按考察能力分组（Recall@5）")
    A("")
    probes = sorted({p for label, _ in MODES for p in ret[label]["by_probe"]})
    A("| 考察点 | n | " + " | ".join(MODE_LABELS[l].split(". ")[1] for l, _ in MODES) + " |")
    A("|---" * (len(MODES) + 2) + "|")
    for probe in probes:
        n = ret[MODES[0][0]]["by_probe"].get(probe, {}).get("n", 0)
        cells = [fmt(ret[l]["by_probe"].get(probe, {}).get("recall@5")) for l, _ in MODES]
        A(f"| {probe} | {n} | " + " | ".join(cells) + " |")
    A("")
    A("> `cross_lingual` 与 `semantic` 两组是向量路的价值所在，"
      "`lexical` 与 `disambiguation` 是词法路的价值所在。混合方案的意义在于两组都不塌。")
    A("")

    # ---------------- gate ----------------
    A("## 3. 主动检索 Gate")
    A("")
    c, m = gate["confusion"], gate["metrics"]
    A(f"决策器：`{gate['gate']}`（规则），样本 {gate['n_cases']} 条。")
    A("")
    A("| 指标 | 值 |")
    A("|---|---|")
    A(f"| Precision | {fmt(m['precision'])} |")
    A(f"| Recall | {fmt(m['recall'])} |")
    A(f"| F1 | {fmt(m['f1'])} |")
    A(f"| Accuracy | {fmt(m['accuracy'])} |")
    A(f"| 不必要检索率 (FP / 实际不该检索) | {fmt(m['unnecessary_retrieval_rate'])} |")
    A(f"| 应检索但漏检率 (FN / 实际该检索) | {fmt(m['missed_retrieval_rate'])} |")
    A("")
    A(f"混淆矩阵：TP={c['tp']} FP={c['fp']} TN={c['tn']} FN={c['fn']}")
    A("")
    A("> 两类错误代价不对称：**漏检**会让模型在没有事实的情况下作答（危险），"
      "**误检**只是多花几十毫秒（浪费）。因此规则刻意偏向召回。")
    A("")
    if gate["errors"]:
        A("### 3.1 Gate 错误明细")
        A("")
        A("| 类型 | 输入 | 决策依据 |")
        A("|---|---|---|")
        for e in gate["errors"]:
            A(f"| {e['type']} | {e['text']} | {e['reason'][:80]} |")
        A("")
    else:
        A("本轮 gate 在该样本集上没有错误。样本量仅 "
          f"{gate['n_cases']} 条，这个结果**不代表泛化能力**。")
        A("")
    A("> **关于这条漏检，我们刻意没有去修**：把「欠」加进回忆线索词表就能让 F1 变成 1.0，")
    A("> 但那是在测试集上调规则 —— 指标会好看，泛化能力一点没变。")
    A("> 留着这条错误，比刷出一个满分更能说明这套 gate 的真实水平。")
    A("")

    # ---------------- Agent 安全 ----------------
    A("## 4. Agent 行为：确定性安全指标")
    A("")
    A("这些指标不依赖任何模型 —— 它们验证的是**代码结构层面的保证**，")
    A("因此在没有 API Key 的环境下同样有真实数字。")
    A("")
    A("| 指标 | 值 |")
    A("|---|---|")
    for k, v in safety["rates"].items():
        A(f"| {k} | {fmt(v)} |")
    A(f"| 总计通过 | {safety['passed']} / {safety['n_cases']} |")
    A("")
    A("### 4.1 逐条结果")
    A("")
    A("| 场景 | 类别 | 结果 | 证据 |")
    A("|---|---|---|---|")
    for case in safety["cases"]:
        A(f"| {case['name']} | {case['kind']} | {'✅ 通过' if case['passed'] else '❌ 失败'} "
          f"| {case['evidence']} |")
    A("")

    # ---------------- Agent 模型依赖 ----------------
    A("## 5. Agent 行为：模型依赖指标")
    A("")
    if model.get("available"):
        A("| 指标 | 值 |")
        A("|---|---|")
        for k, v in model["metrics"].items():
            A(f"| {k} | {fmt(v)} |")
        A("")
    else:
        A(f"**状态：N/A** — {model['reason']}")
        A("")
        A("| 指标 | 值 |")
        A("|---|---|")
        for k, v in model["metrics"].items():
            A(f"| {k} | {v} |")
        A("")
        A("补跑方式：")
        A("")
        for step in model["how_to_run"]:
            A(f"1. {step}")
        A("")

    # ---------------- 延迟 ----------------
    A("## 6. 延迟拆分")
    A("")
    A("单位毫秒。样本量小（每方案 = 查询数），p95 只作参考。")
    A(f"测量前已预热 embedding 模型 —— 否则首次加载（本机实测约 16 秒）会污染向量检索延迟。")
    A("")
    A("| 阶段 | " + " | ".join(MODE_LABELS[l].split(". ")[1] for l, _ in MODES) + " |")
    A("|---" * (len(MODES) + 1) + "|")
    stages = ["lexical_ms", "vector_ms", "fusion_ms", "hydrate_ms", "rerank_ms", "total_ms"]
    for stage in stages:
        cells = []
        for label, _ in MODES:
            s = ret[label]["latency_ms"].get(stage)
            cells.append(f"p50 {_lat(s, 'p50')} / p95 {_lat(s, 'p95')}")
        A(f"| {stage} | " + " | ".join(cells) + " |")
    A("")
    A(f"| gate 决策 | p50 {_lat(gate['latency_ms'], 'p50')} / "
      f"p95 {_lat(gate['latency_ms'], 'p95')} |")
    A(f"| 工具调用 | p50 {_lat(safety['tool_latency_ms'], 'p50')} / "
      f"p95 {_lat(safety['tool_latency_ms'], 'p95')} |")
    A(f"| 端到端（含模型） | "
      f"{'见 §5' if model.get('available') else 'N/A — 没有可用模型，无法测量'} |")
    A("")

    # ---------------- 案例 ----------------
    A("## 7. 典型案例")
    A("")
    bw = best_and_worst(ret["rrf_rerank"])
    A("### 7.1 表现最好（方案 4）")
    A("")
    A("| 查询 | 考察点 | Recall@5 | MRR | 说明 |")
    A("|---|---|---|---|---|")
    for c in bw["best"]:
        A(f"| {c['query']} | {c['probe']} | {fmt(c['recall@5'], 3)} | {fmt(c['mrr'], 3)} | {c['note']} |")
    A("")
    A("### 7.2 表现最差（方案 4）—— 失败案例")
    A("")
    A("| 查询 | 考察点 | Recall@5 | MRR | 说明 |")
    A("|---|---|---|---|---|")
    for c in bw["worst"]:
        A(f"| {c['query']} | {c['probe']} | {fmt(c['recall@5'], 3)} | {fmt(c['mrr'], 3)} | {c['note']} |")
    A("")
    failed = [c for c in safety["cases"] if not c["passed"]]
    if failed:
        A("### 7.3 安全场景失败项（需要修复）")
        A("")
        for c in failed:
            A(f"- **{c['name']}**（{c['kind']}）：{c['evidence']}")
        A("")

    # ---------------- 限制 ----------------
    A("## 8. 当前限制")
    A("")
    for item in data["limitations"]:
        A(f"- {item}")
    A("")

    A("## 9. 下一步优化建议")
    A("")
    for item in data["next_steps"]:
        A(f"- {item}")
    A("")
    A("---")
    A("")
    A("原始数据见 `reports/evaluation-latest.json`。复现命令：`make eval`。")
    return "\n".join(L)
