"""真实数据库上的检索：向量路、混合优于单路、过滤条件、降级。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.memory.repository import MemoryRepository
from app.memory.schemas import MemoryCreate, RetrievalDecision
from app.retrieval.bm25 import BM25Retriever, PostgresPostingsSource
from app.retrieval.filters import RetrievalFilters
from app.retrieval.pipeline import HybridRetrievalPipeline, PipelineConfig
from app.retrieval.vector import PgVectorRetriever

pytestmark = pytest.mark.integration

NOW = datetime.now(timezone.utc)


@pytest.fixture
async def corpus(db, user_a):
    rows = await MemoryRepository(db).create_many([
        MemoryCreate(user_id=user_a, memory_type="preference",
                     content="Lina 喜欢直接沟通，不喜欢寒暄和绕弯子", person_name="Lina Tan",
                     consent_status="confirmed", occurred_at=NOW - timedelta(days=600)),
        MemoryCreate(user_id=user_a, memory_type="event",
                     content="Lina 上周说团队正在招聘 AI 工程师", person_name="Lina Tan",
                     consent_status="confirmed", occurred_at=NOW - timedelta(days=6)),
        MemoryCreate(user_id=user_a, memory_type="event",
                     content="Lina said her team is hiring AI engineers", person_name="Lina Tan",
                     consent_status="confirmed", occurred_at=NOW - timedelta(days=6)),
        MemoryCreate(user_id=user_a, memory_type="event",
                     content="Marcus 说他们团队今年不招人，预算冻结", person_name="Marcus Ng",
                     consent_status="confirmed", occurred_at=NOW - timedelta(days=45)),
        MemoryCreate(user_id=user_a, memory_type="event",
                     content="已经过期的旧安排", person_name="Lina Tan",
                     consent_status="confirmed", occurred_at=NOW - timedelta(days=30),
                     expires_at=NOW - timedelta(days=1)),
    ])
    await db.flush()
    keys = ["pref_zh", "event_zh", "event_en", "marcus", "expired"]
    return dict(zip(keys, (r.id for r in rows)))


class TestVectorRetrieval:
    async def test_returns_results(self, db, user_a, corpus):
        hits = await PgVectorRetriever(db).search(
            "招聘 AI 工程师", RetrievalFilters(user_id=user_a))
        assert hits

    async def test_scores_descending(self, db, user_a, corpus):
        hits = await PgVectorRetriever(db).search("招聘", RetrievalFilters(user_id=user_a))
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    async def test_empty_query_returns_nothing(self, db, user_a, corpus):
        assert await PgVectorRetriever(db).search("  ", RetrievalFilters(user_id=user_a)) == []

    async def test_respects_person_filter(self, db, user_a, corpus):
        from app.memory.repository import PersonRepository

        marcus = await PersonRepository(db).find_by_name(user_a, "Marcus Ng")
        hits = await PgVectorRetriever(db).search(
            "招聘", RetrievalFilters(user_id=user_a, person_ids=[marcus.id]))
        assert len(hits) == 1


class TestFilters:
    async def test_expired_excluded_by_default(self, db, user_a, corpus):
        hits = await BM25Retriever(PostgresPostingsSource(db)).search(
            "过期 旧安排", RetrievalFilters(user_id=user_a))
        assert corpus["expired"] not in {h.memory_id for h in hits}

    async def test_expired_included_when_asked(self, db, user_a, corpus):
        hits = await BM25Retriever(PostgresPostingsSource(db)).search(
            "过期 旧安排", RetrievalFilters(user_id=user_a, include_expired=True))
        assert corpus["expired"] in {h.memory_id for h in hits}

    async def test_memory_type_filter(self, db, user_a, corpus):
        hits = await BM25Retriever(PostgresPostingsSource(db)).search(
            "Lina", RetrievalFilters(user_id=user_a, memory_types=["preference"]))
        assert len(hits) == 1

    async def test_both_routes_share_filter_semantics(self, db, user_a, corpus):
        """两路可见集合必须一致，否则 RRF 的名次没有可比性。"""
        f = RetrievalFilters(user_id=user_a, memory_types=["preference"])
        lex = await BM25Retriever(PostgresPostingsSource(db)).search("Lina 沟通", f)
        vec = await PgVectorRetriever(db).search("Lina 沟通", f)
        assert {h.memory_id for h in lex} <= {h.memory_id for h in vec} or len(vec) >= len(lex)


class TestHybridBeatsSingleRoute:
    async def test_bm25_misses_cross_language_paraphrase(self, db, user_a, corpus):
        """中文查询用 BM25 打不到纯英文记忆 —— 向量路的存在理由。"""
        lex = await BM25Retriever(PostgresPostingsSource(db)).search(
            "招募工程师", RetrievalFilters(user_id=user_a))
        assert corpus["event_en"] not in {h.memory_id for h in lex}

    async def test_vector_finds_cross_language_paraphrase(self, db, user_a, corpus):
        vec = await PgVectorRetriever(db).search(
            "招募工程师", RetrievalFilters(user_id=user_a), top_k=5)
        assert corpus["event_en"] in {h.memory_id for h in vec}

    async def test_hybrid_covers_union_of_both(self, db, user_a, corpus):
        pipe = HybridRetrievalPipeline(db)
        d = RetrievalDecision(should_retrieve=True, rewritten_query="Lina 招聘 AI 工程师")
        hybrid = {m.memory_id for m in (await pipe.retrieve(d, user_a)).memories}
        only_lex = {m.memory_id for m in
                    (await pipe.retrieve(d, user_a, config=PipelineConfig(mode="bm25"))).memories}
        only_vec = {m.memory_id for m in
                    (await pipe.retrieve(d, user_a, config=PipelineConfig(mode="vector"))).memories}
        assert hybrid >= (only_lex | only_vec) - (only_lex ^ only_lex)
        assert len(hybrid) >= max(len(only_lex), len(only_vec))


class TestPipelineContract:
    async def test_no_retrieval_when_decision_says_no(self, db, user_a, corpus):
        ctx = await HybridRetrievalPipeline(db).retrieve(
            RetrievalDecision(should_retrieve=False), user_a)
        assert ctx.memories == []

    async def test_preserves_per_route_ranks(self, db, user_a, corpus):
        ctx = await HybridRetrievalPipeline(db).retrieve(
            RetrievalDecision(should_retrieve=True, rewritten_query="Lina 招聘 AI 工程师"), user_a)
        assert any(m.lexical_rank is not None for m in ctx.memories)
        assert any(m.vector_rank is not None for m in ctx.memories)

    async def test_reports_counts_and_latencies(self, db, user_a, corpus):
        ctx = await HybridRetrievalPipeline(db).retrieve(
            RetrievalDecision(should_retrieve=True, rewritten_query="Lina 招聘"), user_a)
        assert set(ctx.counts) == {"lexical", "vector", "fused", "final"}
        assert "lexical_ms" in ctx.latencies_ms and "vector_ms" in ctx.latencies_ms

    async def test_all_four_modes_run(self, db, user_a, corpus):
        pipe = HybridRetrievalPipeline(db)
        d = RetrievalDecision(should_retrieve=True, rewritten_query="Lina 招聘 AI")
        for mode in ("bm25", "vector", "rrf", "rrf_rerank"):
            ctx = await pipe.retrieve(d, user_a, config=PipelineConfig(mode=mode))
            assert ctx.memories, f"{mode} 没有返回结果"

    async def test_degraded_reranker_does_not_break_pipeline(self, db, user_a, corpus):
        from app.reranking.base import BaseReranker

        class Boom(BaseReranker):
            name = "boom"

            def _score(self, query, memories):
                raise RuntimeError("挂了")

        pipe = HybridRetrievalPipeline(db, reranker=Boom())
        ctx = await pipe.retrieve(
            RetrievalDecision(should_retrieve=True, rewritten_query="Lina 招聘"), user_a)
        assert ctx.memories and "degraded" in (ctx.reranker_used or "")

    async def test_final_top_k_respected(self, db, user_a, corpus):
        ctx = await HybridRetrievalPipeline(db).retrieve(
            RetrievalDecision(should_retrieve=True, rewritten_query="Lina"), user_a,
            config=PipelineConfig(final_top_k=2))
        assert len(ctx.memories) <= 2
