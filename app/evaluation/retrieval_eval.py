"""检索评测：四种方案跑同一份查询集，同一份代码路径。

方案定义（与 README 一一对应）：
1. bm25_only        —— 只走词法
2. vector_only      —— 只走向量
3. rrf              —— 两路 + RRF 融合
4. rrf_rerank       —— 两路 + RRF + reranker

重要：四种方案共用 `HybridRetrievalPipeline`，只改 `PipelineConfig.mode`。
不存在"评测走一套、线上走另一套"的可能。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.evaluation.datasets import RETRIEVAL_CASES, RetrievalCase
from app.evaluation.metrics import (
    latency_summary, mean, ndcg_at_k, recall_at_k, reciprocal_rank,
)
from app.memory.schemas import RetrievalDecision
from app.retrieval.pipeline import HybridRetrievalPipeline, PipelineConfig

MODES: list[tuple[str, str]] = [
    ("bm25_only", "bm25"),
    ("vector_only", "vector"),
    ("rrf", "rrf"),
    ("rrf_rerank", "rrf_rerank"),
]

#: 评测固定 top_k=10，让四种方案在同一截断下可比
EVAL_TOP_K = 10


@dataclass
class CaseResult:
    query: str
    probe: str
    retrieved: list[str]
    relevant: list[str]
    recall_1: float
    recall_5: float
    mrr: float
    ndcg_5: float
    latencies_ms: dict[str, float] = field(default_factory=dict)
    note: str = ""


async def eval_one_mode(
    session: AsyncSession, user_id: str, key_map: dict[str, str], mode: str
) -> dict[str, Any]:
    """跑一种方案，返回聚合指标 + 逐条结果。"""
    pipeline = HybridRetrievalPipeline(session)
    cfg = PipelineConfig(mode=mode, final_top_k=EVAL_TOP_K, rerank_top_k=20)
    results: list[CaseResult] = []
    lat: dict[str, list[float]] = {}

    for case in RETRIEVAL_CASES:
        relevant_ids = {key_map[k] for k in case.relevant if k in key_map}
        if not relevant_ids:
            continue  # 语料里没有这条标注对应的记忆，跳过而不是算成 0
        decision = RetrievalDecision(
            should_retrieve=True, rewritten_query=case.query,
            reason="evaluation", decided_by="rule",
        )
        ctx = await pipeline.retrieve(decision, user_id, config=cfg)
        retrieved = [m.memory_id for m in ctx.memories]
        for k, v in ctx.latencies_ms.items():
            lat.setdefault(k, []).append(v)
        results.append(
            CaseResult(
                query=case.query, probe=case.probe, retrieved=retrieved,
                relevant=sorted(relevant_ids),
                recall_1=recall_at_k(retrieved, relevant_ids, 1),
                recall_5=recall_at_k(retrieved, relevant_ids, 5),
                mrr=reciprocal_rank(retrieved, relevant_ids),
                ndcg_5=ndcg_at_k(retrieved, relevant_ids, 5),
                latencies_ms=dict(ctx.latencies_ms), note=case.note,
            )
        )

    by_probe: dict[str, list[CaseResult]] = {}
    for r in results:
        by_probe.setdefault(r.probe, []).append(r)

    return {
        "mode": mode,
        "n_cases": len(results),
        "top_k": EVAL_TOP_K,
        "metrics": {
            "recall@1": round(mean([r.recall_1 for r in results]), 4),
            "recall@5": round(mean([r.recall_5 for r in results]), 4),
            "mrr": round(mean([r.mrr for r in results]), 4),
            "ndcg@5": round(mean([r.ndcg_5 for r in results]), 4),
        },
        "by_probe": {
            probe: {
                "n": len(rs),
                "recall@5": round(mean([r.recall_5 for r in rs]), 4),
                "mrr": round(mean([r.mrr for r in rs]), 4),
            }
            for probe, rs in sorted(by_probe.items())
        },
        "latency_ms": {k: latency_summary(v) for k, v in sorted(lat.items())},
        "cases": [
            {
                "query": r.query, "probe": r.probe, "recall@5": round(r.recall_5, 3),
                "mrr": round(r.mrr, 3), "ndcg@5": round(r.ndcg_5, 3),
                "n_relevant": len(r.relevant), "n_retrieved": len(r.retrieved),
                "note": r.note,
            }
            for r in results
        ],
    }


async def run(session: AsyncSession, user_id: str, key_map: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, mode in MODES:
        out[label] = await eval_one_mode(session, user_id, key_map, mode)
    return out


def best_and_worst(mode_result: dict[str, Any], n: int = 3) -> dict[str, list[dict]]:
    cases = sorted(mode_result["cases"], key=lambda c: (c["recall@5"], c["mrr"]))
    return {"worst": cases[:n], "best": list(reversed(cases[-n:]))}
