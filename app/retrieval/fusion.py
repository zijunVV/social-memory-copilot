"""Reciprocal Rank Fusion。

    RRF(d) = Σ_r  1 / (k + rank_r(d))

选它而不是加权分数相加的原因：BM25 分数和余弦相似度**量纲完全不同**
（前者无上界、随语料统计漂移；后者在 [0,1]），任何"归一化后加权"都要引入
一个没有依据的缩放假设。RRF 只用名次，天然免疫量纲问题，而且每一步都能人肉复算。

k 的含义：名次的平滑常数。k 越大，头部名次的优势越小、两路一致性的权重越大。
k=60 取自 Cormack et al. (2009) 的原始设定，作为无调参依据时的默认值。
本项目在评测里如实报告"未对 k 做调参"。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FusedHit:
    memory_id: str
    fusion_score: float = 0.0
    lexical_rank: int | None = None
    lexical_score: float | None = None
    vector_rank: int | None = None
    vector_score: float | None = None
    contributions: dict[str, float] = field(default_factory=dict)


def reciprocal_rank_fusion(
    lexical: list[tuple[str, float]],
    vector: list[tuple[str, float]],
    *,
    k: int = 60,
    weights: tuple[float, float] = (1.0, 1.0),
    top_k: int | None = None,
) -> list[FusedHit]:
    """输入两路 (memory_id, score) 的**有序**列表，输出融合后的有序列表。

    每条结果都保留 lexical_rank / vector_rank / 各路贡献，可解释、可在报告里逐条核对。
    """
    hits: dict[str, FusedHit] = {}
    w_lex, w_vec = weights

    for rank, (mid, score) in enumerate(lexical, start=1):
        h = hits.setdefault(mid, FusedHit(memory_id=mid))
        h.lexical_rank, h.lexical_score = rank, score
        c = w_lex / (k + rank)
        h.contributions["lexical"] = round(c, 8)
        h.fusion_score += c

    for rank, (mid, score) in enumerate(vector, start=1):
        h = hits.setdefault(mid, FusedHit(memory_id=mid))
        h.vector_rank, h.vector_score = rank, score
        c = w_vec / (k + rank)
        h.contributions["vector"] = round(c, 8)
        h.fusion_score += c

    out = sorted(hits.values(), key=lambda h: (-h.fusion_score, h.memory_id))
    for h in out:
        h.fusion_score = round(h.fusion_score, 8)
    return out[:top_k] if top_k else out
