"""混合检索流水线：gate → 两路召回 → RRF → rerank → 调权 → 带引用的上下文。

`retrieve()` 是唯一入口。`mode` 参数让评测可以只跑其中一路，
四种方案（bm25 / vector / rrf / rrf+rerank）走的是**同一份代码**，
不存在"评测用一套、线上用另一套"的问题。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import Memory, Person
from app.memory.schemas import MemoryContext, RetrievalDecision, RetrievedMemory
from app.observability.logging import get_logger
from app.reranking.base import BaseReranker
from app.reranking.factory import build_reranker
from app.retrieval.bm25 import BM25Retriever, PostgresPostingsSource
from app.retrieval.filters import RetrievalFilters
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.scoring import apply_adjustments
from app.retrieval.vector import PgVectorRetriever

log = get_logger("retrieval")

RetrievalMode = Literal["bm25", "vector", "rrf", "rrf_rerank"]


@dataclass
class PipelineConfig:
    mode: RetrievalMode = "rrf_rerank"
    bm25_top_k: int | None = None
    vector_top_k: int | None = None
    rrf_k: int | None = None
    final_top_k: int | None = None
    rerank_top_k: int | None = None
    apply_score_adjustments: bool = True


class HybridRetrievalPipeline:
    def __init__(
        self,
        session: AsyncSession,
        *,
        lexical: BM25Retriever | None = None,
        vector: PgVectorRetriever | None = None,
        reranker: BaseReranker | None = None,
    ) -> None:
        self.s = session
        self.lexical = lexical or BM25Retriever(PostgresPostingsSource(session))
        self.vector = vector or PgVectorRetriever(session)
        self._reranker = reranker

    async def reranker(self) -> BaseReranker:
        if self._reranker is None:
            self._reranker = build_reranker()
        return self._reranker

    async def retrieve(
        self,
        decision: RetrievalDecision,
        user_id: str,
        *,
        config: PipelineConfig | None = None,
    ) -> MemoryContext:
        cfg = config or PipelineConfig()
        s = get_settings()
        lat: dict[str, float] = {}

        if not decision.should_retrieve:
            return MemoryContext(decision=decision, memories=[], latencies_ms={})

        query = decision.rewritten_query or ""
        filters = RetrievalFilters(
            user_id=user_id,
            person_ids=[decision.person_filter] if decision.person_filter else None,
            memory_types=list(decision.memory_types) or None,
            time_start=decision.time_range.start if decision.time_range else None,
            time_end=decision.time_range.end if decision.time_range else None,
        )

        lex_hits, vec_hits = [], []
        if cfg.mode in ("bm25", "rrf", "rrf_rerank"):
            t0 = time.perf_counter()
            lex_hits = await self.lexical.search(
                query, filters, top_k=cfg.bm25_top_k or s.bm25_top_k
            )
            lat["lexical_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        if cfg.mode in ("vector", "rrf", "rrf_rerank"):
            t0 = time.perf_counter()
            vec_hits = await self.vector.search(
                query, filters, top_k=cfg.vector_top_k or s.vector_top_k
            )
            lat["vector_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # ---- 融合 ----
        t0 = time.perf_counter()
        if cfg.mode == "bm25":
            fused = reciprocal_rank_fusion([(h.memory_id, h.score) for h in lex_hits], [],
                                           k=cfg.rrf_k or s.rrf_k)
        elif cfg.mode == "vector":
            fused = reciprocal_rank_fusion([], [(h.memory_id, h.score) for h in vec_hits],
                                           k=cfg.rrf_k or s.rrf_k)
        else:
            fused = reciprocal_rank_fusion(
                [(h.memory_id, h.score) for h in lex_hits],
                [(h.memory_id, h.score) for h in vec_hits],
                k=cfg.rrf_k or s.rrf_k,
            )
        lat["fusion_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # ---- 取回内容 ----
        candidate_cap = cfg.rerank_top_k or s.rerank_top_k
        fused = fused[:candidate_cap]
        t0 = time.perf_counter()
        memories = await self._hydrate(user_id, fused)
        lat["hydrate_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # ---- 重排 ----
        reranker_used = None
        if cfg.mode == "rrf_rerank" and memories:
            rr = await self.reranker()
            result = rr.rerank(query, memories)
            memories = result.memories
            reranker_used = result.reranker
            lat["rerank_ms"] = result.latency_ms
            log.info(
                "rerank_done", reranker=result.reranker, degraded=result.degraded,
                moved=result.moved_count, max_move=result.max_move,
                latency_ms=result.latency_ms,
            )

        # ---- 透明调权 ----
        if cfg.apply_score_adjustments:
            person_name = None
            if decision.person_filter:
                person_name = next(
                    (m.person_name for m in memories if m.person_id == decision.person_filter), None
                )
            memories = apply_adjustments(memories, query_person_name=person_name)
        else:
            for i, m in enumerate(memories):
                m.final_score = float(len(memories) - i)

        final = memories[: (cfg.final_top_k or s.final_top_k)]
        lat["total_ms"] = round(sum(v for k, v in lat.items() if k.endswith("_ms")), 2)

        log.info(
            "retrieval_done", mode=cfg.mode, lexical=len(lex_hits), vector=len(vec_hits),
            fused=len(fused), final=len(final), latencies_ms=lat,
        )
        return MemoryContext(
            decision=decision, memories=final, reranker_used=reranker_used, latencies_ms=lat,
            counts={
                "lexical": len(lex_hits), "vector": len(vec_hits),
                "fused": len(fused), "final": len(final),
            },
        )

    async def _hydrate(self, user_id: str, fused) -> list[RetrievedMemory]:
        """把 memory_id 换成完整内容。这里再做一次 user_id 校验（纵深防御）。"""
        if not fused:
            return []
        ids = [h.memory_id for h in fused]
        stmt = (
            select(Memory, Person.display_name)
            .outerjoin(Person, Person.id == Memory.person_id)
            .where(Memory.user_id == user_id, Memory.id.in_(ids))
        )
        rows = {r[0].id: (r[0], r[1]) for r in (await self.s.execute(stmt)).all()}
        out: list[RetrievedMemory] = []
        for h in fused:
            hit = rows.get(h.memory_id)
            if hit is None:
                continue  # 被 user_id 过滤掉的，直接丢弃
            mem, pname = hit
            out.append(
                RetrievedMemory(
                    memory_id=mem.id, content=mem.content, memory_type=mem.memory_type,
                    person_id=mem.person_id, person_name=pname,
                    importance=mem.importance, confidence=mem.confidence,
                    occurred_at=mem.occurred_at, consent_status=mem.consent_status,
                    lexical_rank=h.lexical_rank, lexical_score=h.lexical_score,
                    vector_rank=h.vector_rank, vector_score=h.vector_score,
                    fusion_score=h.fusion_score,
                )
            )
        return out
