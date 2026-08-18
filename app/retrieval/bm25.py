"""BM25 词法检索。

拆成两层，好处是打分逻辑可以脱离数据库单测：

- `PostingsSource`：给定 user_id + 查询词 + 过滤条件，返回倒排表和语料统计。
- `BM25Retriever`：纯打分。公式是 Robertson/Sparck-Jones 的标准 BM25，
  IDF 用带 0.5 平滑的 probabilistic 版本并 clamp 到 >=0（避免高频词出负分）。

    idf(t)   = ln( (N - df + 0.5) / (df + 0.5) + 1 )
    score(d) = Σ_t idf(t) · tf·(k1+1) / (tf + k1·(1 - b + b·dl/avgdl))

k1=1.2 / b=0.75 是标准取值；它们在 `Settings` 里有注释，不是魔法常数。
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import Memory, MemoryTerm, utcnow
from app.retrieval.filters import RetrievalFilters
from app.retrieval.text import Tokenizer, get_tokenizer


@dataclass(frozen=True)
class Posting:
    memory_id: str
    term: str
    tf: int
    doc_len: int


@dataclass(frozen=True)
class CorpusStats:
    n_docs: int
    avg_doc_len: float


@dataclass(frozen=True)
class LexicalHit:
    memory_id: str
    score: float
    matched_terms: list[str]


@runtime_checkable
class PostingsSource(Protocol):
    async def stats(self, filters: RetrievalFilters) -> CorpusStats:
        ...

    async def postings(self, filters: RetrievalFilters, terms: list[str]) -> list[Posting]:
        ...


class BM25Retriever:
    def __init__(
        self,
        source: PostingsSource,
        tokenizer: Tokenizer | None = None,
        k1: float | None = None,
        b: float | None = None,
    ) -> None:
        s = get_settings()
        self.source = source
        self.tokenizer = tokenizer or get_tokenizer()
        self.k1 = s.bm25_k1 if k1 is None else k1
        self.b = s.bm25_b if b is None else b

    @staticmethod
    def idf(n_docs: int, df: int) -> float:
        return math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def _score_doc(self, tf: int, doc_len: int, idf: float, avgdl: float) -> float:
        denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl if avgdl else 1.0))
        return idf * (tf * (self.k1 + 1.0)) / denom if denom else 0.0

    async def search(
        self, query: str, filters: RetrievalFilters, top_k: int | None = None
    ) -> list[LexicalHit]:
        top_k = top_k or get_settings().bm25_top_k
        terms = self.tokenizer.tokenize(query)
        if not terms:
            return []
        unique_terms = list(dict.fromkeys(terms))

        stats = await self.source.stats(filters)
        if stats.n_docs == 0:
            return []
        postings = await self.source.postings(filters, unique_terms)
        if not postings:
            return []

        df: dict[str, set[str]] = defaultdict(set)
        for p in postings:
            df[p.term].add(p.memory_id)

        scores: dict[str, float] = defaultdict(float)
        matched: dict[str, list[str]] = defaultdict(list)
        avgdl = stats.avg_doc_len or 1.0
        for p in postings:
            idf = self.idf(stats.n_docs, len(df[p.term]))
            if idf <= 0:
                continue
            scores[p.memory_id] += self._score_doc(p.tf, p.doc_len, idf, avgdl)
            matched[p.memory_id].append(p.term)

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [
            LexicalHit(memory_id=mid, score=round(sc, 6), matched_terms=sorted(set(matched[mid])))
            for mid, sc in ranked
        ]


def _apply_filters(stmt, filters: RetrievalFilters):
    """把过滤条件织进 SQL。user_id 永远在最前面。"""
    stmt = stmt.where(Memory.user_id == filters.user_id)
    if filters.consent_statuses:
        stmt = stmt.where(Memory.consent_status.in_(filters.consent_statuses))
    if filters.person_ids:
        stmt = stmt.where(Memory.person_id.in_(filters.person_ids))
    if filters.memory_types:
        stmt = stmt.where(Memory.memory_type.in_(filters.memory_types))
    if filters.time_start:
        stmt = stmt.where(Memory.occurred_at >= filters.time_start)
    if filters.time_end:
        stmt = stmt.where(Memory.occurred_at <= filters.time_end)
    if not filters.include_expired:
        stmt = stmt.where(
            (Memory.expires_at.is_(None)) | (Memory.expires_at > utcnow())
        )
    return stmt


class PostgresPostingsSource:
    """真实倒排表：memory_terms JOIN memories，过滤条件下推到 SQL。"""

    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    async def stats(self, filters: RetrievalFilters) -> CorpusStats:
        from sqlalchemy import func

        stmt = _apply_filters(
            select(func.count(Memory.id), func.coalesce(func.avg(Memory.doc_len), 0.0)), filters
        )
        n, avgdl = (await self.s.execute(stmt)).one()
        return CorpusStats(n_docs=int(n), avg_doc_len=float(avgdl) or 1.0)

    async def postings(self, filters: RetrievalFilters, terms: list[str]) -> list[Posting]:
        if not terms:
            return []
        stmt = select(
            MemoryTerm.memory_id, MemoryTerm.term, MemoryTerm.tf, Memory.doc_len
        ).join(Memory, Memory.id == MemoryTerm.memory_id).where(
            and_(MemoryTerm.user_id == filters.user_id, MemoryTerm.term.in_(terms))
        )
        stmt = _apply_filters(stmt, filters)
        rows = (await self.s.execute(stmt)).all()
        return [Posting(memory_id=r[0], term=r[1], tf=int(r[2]), doc_len=int(r[3])) for r in rows]


class InMemoryPostingsSource:
    """单测用。与 Postgres 版语义一致，但不需要数据库。"""

    def __init__(self, docs: dict[str, list[str]], tokenizer: Tokenizer | None = None) -> None:
        self._tok = tokenizer or get_tokenizer()
        self._docs = {mid: (toks if isinstance(toks, list) else self._tok.tokenize(toks))
                      for mid, toks in docs.items()}

    async def stats(self, filters: RetrievalFilters) -> CorpusStats:
        n = len(self._docs)
        avg = sum(len(t) for t in self._docs.values()) / n if n else 1.0
        return CorpusStats(n_docs=n, avg_doc_len=avg or 1.0)

    async def postings(self, filters: RetrievalFilters, terms: list[str]) -> list[Posting]:
        wanted = set(terms)
        out = []
        for mid, toks in self._docs.items():
            dl = len(toks)
            counts: dict[str, int] = {}
            for t in toks:
                if t in wanted:
                    counts[t] = counts.get(t, 0) + 1
            out.extend(Posting(mid, t, c, dl) for t, c in counts.items())
        return out
