"""统一 Reranker 接口 + 降级链。

约定：`rerank()` **永远不抛异常**。任何内部失败都降级为"保持原序"并把
`degraded=True` 写进结果，让上层可以在 trace 里如实记录降级，而不是让整轮对话挂掉。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from app.memory.schemas import RetrievedMemory
from app.observability.logging import get_logger

log = get_logger("rerank")


@dataclass
class RerankResult:
    memories: list[RetrievedMemory]
    reranker: str
    latency_ms: float
    degraded: bool = False
    error: str | None = None
    #: rerank 前后名次变化：memory_id -> (before, after)
    rank_changes: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def moved_count(self) -> int:
        return sum(1 for b, a in self.rank_changes.values() if b != a)

    @property
    def max_move(self) -> int:
        return max((abs(b - a) for b, a in self.rank_changes.values()), default=0)


class BaseReranker(ABC):
    name: str = "base"

    @abstractmethod
    def _score(self, query: str, memories: list[RetrievedMemory]) -> list[float]:
        """返回与 memories 等长的分数列表，越大越相关。"""

    def rerank(self, query: str, memories: list[RetrievedMemory], top_k: int | None = None) -> RerankResult:
        t0 = time.perf_counter()
        before = {m.memory_id: i for i, m in enumerate(memories)}
        try:
            scores = self._score(query, memories)
            if len(scores) != len(memories):
                raise ValueError(f"{self.name} 返回了 {len(scores)} 个分数，期望 {len(memories)}")
            paired = list(zip(memories, scores))
            paired.sort(key=lambda ms: (-ms[1], ms[0].memory_id))
            ordered = []
            for m, s in paired:
                m.rerank_score = round(float(s), 6)
                ordered.append(m)
            degraded, err = False, None
        except Exception as exc:  # 绝不让 rerank 失败击穿整轮
            log.warning("rerank_degraded", reranker=self.name, error=str(exc)[:200])
            ordered, degraded, err = list(memories), True, str(exc)[:200]

        if top_k:
            ordered = ordered[:top_k]
        after = {m.memory_id: i for i, m in enumerate(ordered)}
        changes = {mid: (before[mid], after[mid]) for mid in after if mid in before}
        return RerankResult(
            memories=ordered, reranker=self.name if not degraded else f"{self.name}(degraded)",
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            degraded=degraded, error=err, rank_changes=changes,
        )


class NoOpReranker(BaseReranker):
    """基线：原样返回。用于评测里隔离 reranker 的贡献。"""

    name = "noop"

    def _score(self, query: str, memories: list[RetrievedMemory]) -> list[float]:
        # 保持融合序：用倒序下标当分数
        return [float(len(memories) - i) for i in range(len(memories))]
