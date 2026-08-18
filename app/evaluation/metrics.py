"""评测指标。全部为标准定义，实现刻意写得直白以便逐条核对。"""

from __future__ import annotations

import math
from statistics import median


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Recall@k = 前 k 个结果覆盖了多少比例的相关文档。"""
    if not relevant:
        return float("nan")
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """前 k 个里至少命中一条即为 1。"""
    if not relevant:
        return float("nan")
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """第一条相关结果名次的倒数。一条都没有则为 0。"""
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def dcg(gains: list[float]) -> float:
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains, start=1))


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """二值相关性的 nDCG@k。"""
    if not relevant:
        return float("nan")
    gains = [1.0 if d in relevant else 0.0 for d in retrieved[:k]]
    ideal = [1.0] * min(len(relevant), k)
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg else 0.0


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def percentile(values: list[float], q: float) -> float:
    """线性插值分位数。样本量小时会明确在报告里标出 n。"""
    if not values:
        return float("nan")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def latency_summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0, "p50": float("nan"), "p95": float("nan"), "mean": float("nan")}
    return {
        "n": len(values),
        "p50": round(percentile(values, 0.50), 2),
        "p95": round(percentile(values, 0.95), 2),
        "mean": round(sum(values) / len(values), 2),
        "max": round(max(values), 2),
    }


def mean(values: list[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else float("nan")
