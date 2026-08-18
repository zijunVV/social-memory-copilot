"""pgvector 向量检索。

- 距离算子用 cosine `<=>`，与迁移里建的 HNSW 索引 `vector_cosine_ops` 一致；
  两者不一致的话索引不会被用上（这是 pgvector 最常见的坑）。
- 相似度 = 1 - cosine_distance，范围 [0, 2] 里实际落在 [0, 1]（向量已 L2 归一）。
- 过滤条件与 BM25 复用同一个 `_apply_filters`，保证两路的可见集合完全一致 ——
  否则 RRF 融合的名次没有可比性。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import Memory
from app.models.embeddings import Embedder, get_embedder
from app.retrieval.bm25 import _apply_filters
from app.retrieval.filters import RetrievalFilters


@dataclass(frozen=True)
class VectorHit:
    memory_id: str
    score: float


@runtime_checkable
class VectorSearcher(Protocol):
    async def search(
        self, query: str, filters: RetrievalFilters, top_k: int | None = None
    ) -> list[VectorHit]:
        ...


class PgVectorRetriever:
    def __init__(self, session: AsyncSession, embedder: Embedder | None = None) -> None:
        self.s = session
        self._embedder = embedder

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = get_embedder()
        return self._embedder

    async def search(
        self, query: str, filters: RetrievalFilters, top_k: int | None = None
    ) -> list[VectorHit]:
        top_k = top_k or get_settings().vector_top_k
        if not query.strip():
            return []
        qvec = self.embedder.embed([query])[0]
        distance = Memory.embedding.cosine_distance(qvec).label("distance")
        stmt = select(Memory.id, distance).where(Memory.embedding.is_not(None))
        stmt = _apply_filters(stmt, filters).order_by(distance).limit(top_k)
        rows = (await self.s.execute(stmt)).all()
        return [VectorHit(memory_id=r[0], score=round(1.0 - float(r[1]), 6)) for r in rows]


class InMemoryVectorRetriever:
    """单测用：直接对给定向量做余弦排序，语义与 pgvector 版一致。"""

    def __init__(self, vectors: dict[str, list[float]], embedder: Embedder) -> None:
        self.vectors = vectors
        self.embedder = embedder

    async def search(
        self, query: str, filters: RetrievalFilters, top_k: int | None = None
    ) -> list[VectorHit]:
        top_k = top_k or get_settings().vector_top_k
        q = self.embedder.embed([query])[0]
        scored = [
            (mid, sum(a * b for a, b in zip(q, v))) for mid, v in self.vectors.items()
        ]
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return [VectorHit(memory_id=m, score=round(s, 6)) for m, s in scored[:top_k]]
