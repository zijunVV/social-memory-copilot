"""时间 / 重要性 / 置信度 的透明调权。

设计红线：这三个信号**只能微调，不能翻盘**。
做法是把它们做成"在归一化相关性之上的加法项"，且权重之和上限 0.25
（见 `Settings.score_w_*` 的注释）。相关性差距大于 0.25 的两条记忆，
无论时间和重要性怎么变，相对顺序都不会颠倒。

每一项调整都写进 `RetrievedMemory.adjustments`，报告和 UI 里逐条可见。
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

from app.config import get_settings
from app.memory.schemas import RetrievedMemory


def recency_score(occurred_at: datetime | None, half_life_days: float, now: datetime | None = None) -> float:
    """指数衰减，半衰期 half_life_days。没有时间的记忆给中性 0.5。"""
    if occurred_at is None:
        return 0.5
    now = now or datetime.now(timezone.utc)
    if occurred_at.tzinfo is None:
        occurred_at = occurred_at.replace(tzinfo=timezone.utc)
    age_days = max((now - occurred_at).total_seconds() / 86400.0, 0.0)
    return math.pow(0.5, age_days / half_life_days) if half_life_days > 0 else 0.5


def apply_adjustments(
    memories: list[RetrievedMemory],
    *,
    query_person_name: str | None = None,
    now: datetime | None = None,
) -> list[RetrievedMemory]:
    """在核心相关性之上加透明调整项，返回按 final_score 排序的新序。"""
    if not memories:
        return []
    s = get_settings()

    base = [m.rerank_score if m.rerank_score is not None else m.fusion_score for m in memories]
    lo, hi = min(base), max(base)
    span = (hi - lo) or 1.0

    from app.retrieval.text import normalize

    qname = normalize(query_person_name or "")
    for m, b in zip(memories, base):
        rel = (b - lo) / span  # 归一化到 [0,1]
        rec = recency_score(m.occurred_at, s.recency_half_life_days, now)
        adj_recency = s.score_w_recency * rec
        adj_importance = s.score_w_importance * m.importance
        adj_confidence = s.score_w_confidence * m.confidence
        adj_person = 0.0
        if qname and m.person_name and normalize(m.person_name) == qname:
            adj_person = s.person_exact_match_boost

        m.adjustments.update({
            "relevance_norm": round(rel, 4),
            "recency": round(adj_recency, 4),
            "importance": round(adj_importance, 4),
            "confidence": round(adj_confidence, 4),
            "person_exact": round(adj_person, 4),
        })
        m.final_score = round(rel + adj_recency + adj_importance + adj_confidence + adj_person, 6)

    return sorted(memories, key=lambda m: (-m.final_score, m.memory_id))


def max_possible_adjustment() -> float:
    """调整项的理论上限。用于在测试里断言"调权翻不动主序"。"""
    s = get_settings()
    return s.score_w_recency + s.score_w_importance + s.score_w_confidence
