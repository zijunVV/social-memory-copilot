"""BM25 打分与检索。用 InMemoryPostingsSource，不需要数据库。"""

from __future__ import annotations

import math

import pytest

from app.retrieval.bm25 import BM25Retriever, InMemoryPostingsSource
from app.retrieval.filters import RetrievalFilters

DOCS = {
    "m1": "Lina 是我以前在新加坡的同事，她喜欢直接沟通",
    "m2": "Lina 上周说团队正在招聘 AI 工程师",
    "m3": "Marcus 在香港做投资研究，喜欢先看数据",
    "m4": "团队招聘进展很慢",
    "m5": "Lina said last week her team is hiring AI engineers",
}
F = RetrievalFilters(user_id="u1")


@pytest.fixture
def retriever():
    return BM25Retriever(InMemoryPostingsSource(DOCS))


class TestIdf:
    def test_rare_term_has_higher_idf(self):
        assert BM25Retriever.idf(100, 1) > BM25Retriever.idf(100, 50)

    def test_idf_never_negative(self):
        """用 +1 平滑版本，避免出现在超半数文档里的词拿到负 IDF 反而降低分数。"""
        assert BM25Retriever.idf(10, 10) >= 0

    def test_matches_closed_form(self):
        n, df = 100, 5
        assert BM25Retriever.idf(n, df) == pytest.approx(math.log((n - df + 0.5) / (df + 0.5) + 1))


class TestSearch:
    async def test_exact_name_and_event_ranks_first(self, retriever):
        hits = await retriever.search("Lina 招聘 AI 工程师", F, top_k=3)
        assert hits[0].memory_id == "m2"

    async def test_returns_matched_terms_for_explainability(self, retriever):
        hits = await retriever.search("新加坡", F, top_k=3)
        assert hits and hits[0].matched_terms

    async def test_empty_query_returns_nothing(self, retriever):
        assert await retriever.search("", F) == []

    async def test_stopword_only_query_returns_nothing(self, retriever):
        assert await retriever.search("的 了 是", F) == []

    async def test_respects_top_k(self, retriever):
        assert len(await retriever.search("Lina 团队 招聘", F, top_k=2)) == 2

    async def test_scores_are_descending(self, retriever):
        hits = await retriever.search("Lina 团队 招聘 AI", F, top_k=5)
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    async def test_cross_language_gap_is_real(self, retriever):
        """英文查询打不到中文语料 —— 这正是必须要有向量路的原因，不是 bug。"""
        assert await retriever.search("hiring engineers", F) != []  # m5 是英文，能命中
        hits = await retriever.search("recruitment", F)
        assert hits == []  # 没有任何文档含这个词形

    async def test_empty_corpus(self):
        r = BM25Retriever(InMemoryPostingsSource({}))
        assert await r.search("anything", F) == []


class TestLengthNormalization:
    async def test_shorter_doc_scores_higher_for_same_tf(self):
        """b=0.75 的作用：同样命中一次，短文档更相关。"""
        docs = {"short": "招聘", "long": "招聘 " + " ".join(f"词{i}" for i in range(60))}
        r = BM25Retriever(InMemoryPostingsSource(docs))
        hits = {h.memory_id: h.score for h in await r.search("招聘", F, top_k=2)}
        assert hits["short"] > hits["long"]
