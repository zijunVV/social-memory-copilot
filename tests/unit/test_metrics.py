"""评测指标的正确性 —— 指标算错会让整份报告失去意义，必须单测。"""

from __future__ import annotations

import math

import pytest

from app.evaluation.metrics import (
    hit_at_k, latency_summary, mean, ndcg_at_k, percentile,
    precision_recall_f1, reciprocal_rank, recall_at_k,
)

REL = {"a", "b"}


class TestRecall:
    def test_perfect(self):
        assert recall_at_k(["a", "b", "c"], REL, 5) == 1.0

    def test_partial(self):
        assert recall_at_k(["a", "x"], REL, 5) == 0.5

    def test_cutoff_applies(self):
        assert recall_at_k(["x", "a", "b"], REL, 1) == 0.0

    def test_no_relevant_is_nan(self):
        assert math.isnan(recall_at_k(["a"], set(), 5))


class TestHit:
    def test_hit(self):
        assert hit_at_k(["x", "a"], REL, 2) == 1.0

    def test_miss(self):
        assert hit_at_k(["x", "y"], REL, 2) == 0.0


class TestReciprocalRank:
    @pytest.mark.parametrize("retrieved,expected", [
        (["a"], 1.0), (["x", "a"], 0.5), (["x", "y", "a"], 1 / 3), (["x", "y"], 0.0), ([], 0.0),
    ])
    def test_values(self, retrieved, expected):
        assert reciprocal_rank(retrieved, REL) == pytest.approx(expected)


class TestNdcg:
    def test_perfect_ranking_is_one(self):
        assert ndcg_at_k(["a", "b", "x"], REL, 3) == pytest.approx(1.0)

    def test_worse_ranking_scores_lower(self):
        assert ndcg_at_k(["x", "a", "b"], REL, 3) < ndcg_at_k(["a", "b", "x"], REL, 3)

    def test_no_hits_is_zero(self):
        assert ndcg_at_k(["x", "y"], REL, 2) == 0.0

    def test_bounded(self):
        assert 0.0 <= ndcg_at_k(["a", "x", "b"], REL, 3) <= 1.0

    def test_known_value(self):
        # 命中在第 2 位：DCG = 1/log2(3)；IDCG(1 relevant) = 1
        assert ndcg_at_k(["x", "a"], {"a"}, 2) == pytest.approx(1 / math.log2(3))


class TestPrf:
    def test_typical(self):
        p, r, f = precision_recall_f1(tp=8, fp=2, fn=2)
        assert p == pytest.approx(0.8) and r == pytest.approx(0.8) and f == pytest.approx(0.8)

    def test_all_zero_safe(self):
        assert precision_recall_f1(0, 0, 0) == (0.0, 0.0, 0.0)

    def test_perfect(self):
        assert precision_recall_f1(5, 0, 0) == (1.0, 1.0, 1.0)


class TestPercentile:
    def test_median(self):
        assert percentile([1, 2, 3], 0.5) == 2

    def test_interpolates(self):
        assert percentile([0, 10], 0.5) == 5

    def test_single_value(self):
        assert percentile([7], 0.95) == 7

    def test_empty_is_nan(self):
        assert math.isnan(percentile([], 0.5))


class TestLatencySummary:
    def test_reports_n_p50_p95(self):
        s = latency_summary([1, 2, 3, 4, 5])
        assert s["n"] == 5 and s["p50"] == 3

    def test_empty_marks_nan_not_zero(self):
        """空样本必须是 NaN，绝不能显示成 0 —— 那会变成伪造的"很快"。"""
        s = latency_summary([])
        assert s["n"] == 0 and math.isnan(s["p50"])


class TestMean:
    def test_ignores_nan(self):
        assert mean([1.0, float("nan"), 3.0]) == 2.0

    def test_all_nan_is_nan(self):
        assert math.isnan(mean([float("nan")]))
