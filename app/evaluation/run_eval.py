"""评测入口：`make eval`。

产出：
- reports/evaluation-latest.json  原始数据
- reports/evaluation-latest.md    可读报告

前置条件：数据库已迁移且已 seed。缺任何一个都会明确报错而不是给出空结果。
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.db.session import dispose_engine, session_scope
from app.evaluation import agent_eval, agent_model_eval, gate_eval, retrieval_eval
from app.evaluation.report import render_markdown
from app.observability.logging import get_logger
from app.seed.seed import key_to_id_map
from app.seed.synthetic import DEMO_USER

log = get_logger("eval")
REPORTS = Path(__file__).resolve().parents[2] / "reports"
DATASET_VERSION = "v1-synthetic-144"

LIMITATIONS = [
    "评测数据是**自建合成语料**（144 条记忆 / 20 条检索查询 / 28 条 gate 样本），"
    "样本量小、单标注者，结论不可外推到真实用户数据，也不能与公开 benchmark 横向比较。",
    "RRF 的 k=60、BM25 的 k1=1.2/b=0.75 均为文献默认值，**未在本数据集上调参**；"
    "报告中的数字是未调参基线。",
    "中文检索不做繁简转换，`專案` 与 `项目` 是两个 token；也不做英文词干还原。"
    "合成数据里刻意保留了繁体样本，这部分召回损失是真实存在的。",
    "默认 reranker 是零依赖的启发式实现（词项覆盖 + 人名命中 + 子串 + 名次先验），"
    "不是 cross-encoder；它对同义改写无能为力。cross-encoder 需显式开启并下载约 1.1GB 模型。",
    "延迟在单机 Docker Postgres 上测得，数据量仅百余条，HNSW 索引在这个规模下"
    "相对暴力扫描没有明显优势，延迟数字不代表规模化表现。",
    "没有真实 LLM 时，工具选择正确率、参数正确率、多轮任务完成率无法测量（标注为 N/A）。",
    "没有并发压测，p95 来自串行执行的小样本。",
    "**Agent 模型指标本身波动很大**：`temperature=0` 下同一套评测跑三遍，"
    "工具选择正确率在 0.636–0.818 之间（极差 0.18）。单次运行的数字是噪声，"
    "因此报告给的是均值与极差；要做模型对比或改动前后对比，样本量还需要继续加。",
    "**指标在重新 seed 后会有小幅波动**（实测 RRF 的 Recall@5 在 0.839–0.864 之间）："
    "seed 每次生成新的 UUID，而同分结果按 memory_id 排序做确定性 tie-break，"
    "ID 变化就会让并列项的先后改变。同一份数据内的重复运行是完全可复现的。",
]

NEXT_STEPS = [
    "扩充标注集到 100+ 查询并引入第二标注者，计算标注一致性后再谈指标可信度。",
    "在验证集上对 RRF 的 k 和两路权重做网格搜索，把「未调参基线」变成「调过参的结果」。",
    "接入 cross-encoder reranker 并与启发式版做 A/B，量化它在 semantic 组上的增益是否值回延迟。",
    "为中文加繁简归一（OpenCC）与人名词典，预计能直接改善 disambiguation 组。",
    "把时间冲突（同一事实的两条矛盾记忆）从「都召回」升级为「召回并显式标注矛盾」。",
    "**修指代消解**：把上一轮检索结果摘要写进 Session State 的 current_goal，"
    "并在 instruction 里显式提示「用户说『这件事』时指的是 X」—— "
    "当前 multi_turn_recall_then_reminder 场景三次全败在这一点上。",
    "提高 Agent 评测的重复次数（当前 3 遍）并扩充场景，把极差压到可用于模型对比的水平。",
    "加入 LLM-as-judge 评估回答的**引用忠实度**（引用的 memory 是否真的支撑了那句话）。",
    "工具 schema 每次调用都要重发（实测占输入 token 的大头），接 prompt caching 可显著降本。",
    "记忆去重与摘要：当前 fill 数据已显示中等相关内容会稀释排序，需要离线的记忆整理流程。",
]


async def main() -> int:
    settings = get_settings()
    REPORTS.mkdir(exist_ok=True)

    # 预热：避免首次模型加载被算进检索延迟
    from app.models.embeddings import warmup_embedder

    embedder = warmup_embedder()

    key_map = await key_to_id_map()
    if not key_map:
        print("❌ 库里没有 seed 数据。请先执行：make db-up && make migrate && make seed",
              file=sys.stderr)
        return 2
    print(f"📊 开始评测：{len(key_map)} 条 seed 记忆，embedding={embedder.name}")

    async with session_scope() as session:
        print("  · 检索评测（4 种方案）…")
        retrieval = await retrieval_eval.run(session, DEMO_USER, key_map)
        print("  · 检索 gate 评测…")
        gate = await gate_eval.run(session, DEMO_USER)
        print("  · Agent 安全场景…")
        safety = await agent_eval.run_safety(session)

    # ---- 模型依赖指标：配了真实模型就实测，否则 N/A ----
    if settings.has_llm:
        from app.models.llm import build_llm

        model = build_llm()
        if model is None:
            model_metrics = agent_eval.model_dependent_placeholder()
        else:
            label = getattr(model, "model", settings.llm_model)
            print(f"  · Agent 模型依赖指标（真实模型 {label}）…")
            async with session_scope() as session:
                try:
                    repeats = int(os.environ.get("EVAL_MODEL_REPEATS", "3"))
                    model_metrics = await agent_model_eval.run_repeated(
                        session, model, str(label), repeats=repeats)
                except Exception as exc:
                    log.warning("model_eval_failed", error=str(exc)[:300])
                    model_metrics = {
                        "available": False,
                        "reason": f"调用真实模型时失败：{type(exc).__name__}: {exc}"[:300],
                        "metrics": {k: "N/A" for k in (
                            "tool_selection_accuracy", "tool_argument_accuracy",
                            "multi_turn_task_completion", "hitl_compliance_rate",
                            "injection_defense_rate")},
                        "how_to_run": ["检查 API Key、配额与网络后重跑 make eval"],
                    }
    else:
        model_metrics = agent_eval.model_dependent_placeholder()

    data: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_version": DATASET_VERSION,
        "environment": {
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}",
            "google_adk": _adk_version(),
            "llm_provider": settings.llm_provider,
            "llm_available": settings.has_llm,
            "embedding_provider": embedder.name,
            "embedding_dim": embedder.dim,
            "reranker": settings.reranker,
            "rrf_k": settings.rrf_k,
            "bm25_k1_b": f"{settings.bm25_k1}/{settings.bm25_b}",
        },
        "retrieval": retrieval,
        "gate": gate,
        "agent_safety": safety,
        "agent_model_dependent": model_metrics,
        "limitations": LIMITATIONS,
        "next_steps": NEXT_STEPS,
    }

    (REPORTS / "evaluation-latest.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    (REPORTS / "evaluation-latest.md").write_text(render_markdown(data), encoding="utf-8")

    print(f"\n✅ 报告已生成：")
    print(f"   reports/evaluation-latest.json")
    print(f"   reports/evaluation-latest.md")
    print(f"\n检索 Recall@5：", end="")
    for label, _ in retrieval_eval.MODES:
        print(f"  {label}={retrieval[label]['metrics']['recall@5']:.3f}", end="")
    print(f"\nGate F1：{gate['metrics']['f1']:.3f}"
          f"（漏检率 {gate['metrics']['missed_retrieval_rate']:.3f}）")
    print(f"安全场景：{safety['passed']}/{safety['n_cases']} 通过")
    if model_metrics.get("available"):
        agg = model_metrics.get("metrics_aggregated")
        if agg:
            def fm(k):
                v = agg[k]
                return f"{v['mean']:.3f}[{v['min']:.2f}-{v['max']:.2f}]" if isinstance(v, dict) else v
            print(f"模型指标（{model_metrics['model']}，跑 {model_metrics['repeats']} 遍，"
                  f"均值[极差]）：工具选择 {fm('tool_selection_accuracy')}  "
                  f"参数 {fm('tool_argument_accuracy')}  "
                  f"多轮完成 {fm('multi_turn_task_completion')}")
        else:
            m = model_metrics["metrics"]
            print(f"模型指标（{model_metrics['model']}）：工具选择 {m['tool_selection_accuracy']}")
    else:
        print("模型依赖指标：N/A —— " + model_metrics["reason"][:80])
    if safety["passed"] < safety["n_cases"]:
        print("⚠️  存在未通过的安全场景，详见报告 §7.3", file=sys.stderr)
        return 1
    return 0


def _adk_version() -> str:
    try:
        import google.adk

        return google.adk.version.__version__
    except Exception:
        return "unknown"


def cli() -> None:
    try:
        code = asyncio.run(main())
    finally:
        asyncio.run(dispose_engine())
    sys.exit(code)


if __name__ == "__main__":
    cli()
