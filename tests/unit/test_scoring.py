"""时间/重要性/置信度调权 —— 重点验证"调权不能翻盘"。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.config import get_settings
from app.memory.schemas import RetrievedMemory
from app.retrieval.scoring import apply_adjustments, max_possible_adjustment, recency_score

NOW = datetime(2026, 8, 17, tzinfo=timezone.utc)


class TestRecency:
    def test_now_is_one(self):
        assert recency_score(NOW, 180, NOW) == 1.0

    def test_half_life(self):
        assert recency_score(NOW - timedelta(days=180), 180, NOW) == 0.5

    def test_missing_time_is_neutral(self):
        assert recency_score(None, 180, NOW) == 0.5

    def test_monotonically_decreasing(self):
        a = recency_score(NOW - timedelta(days=10), 180, NOW)
        b = recency_score(NOW - timedelta(days=100), 180, NOW)
        assert a > b

    def test_naive_datetime_treated_as_utc(self):
        assert recency_score(datetime(2026, 8, 17), 180, NOW) == 1.0


class TestAdjustmentsAreBounded:
    def test_total_weight_capped(self):
        """三项权重之和必须远小于 1，否则调权会盖过相关性。"""
        assert max_possible_adjustment() <= 0.25

    def test_relevance_gap_survives_worst_case_adjustment(self):
        """相关性差距大于调权上限时，顺序不可能被翻转。"""
        strong = RetrievedMemory(memory_id="strong", content="x", memory_type="event",
                                 fusion_score=1.0, importance=0.0, confidence=0.0)
        weak = RetrievedMemory(memory_id="weak", content="y", memory_type="event",
                               fusion_score=0.0, importance=1.0, confidence=1.0,
                               occurred_at=NOW)
        out = apply_adjustments([strong, weak], now=NOW)
        assert out[0].memory_id == "strong"


class TestTransparency:
    def test_every_component_recorded(self):
        m = RetrievedMemory(memory_id="a", content="x", memory_type="event", fusion_score=1.0)
        out = apply_adjustments([m], now=NOW)
        assert {"relevance_norm", "recency", "importance", "confidence", "person_exact"} <= set(
            out[0].adjustments
        )

    def test_person_exact_boost_applied(self):
        m = RetrievedMemory(memory_id="a", content="x", memory_type="event",
                            person_name="Lina Tan", fusion_score=1.0)
        out = apply_adjustments([m], query_person_name="Lina Tan", now=NOW)
        assert out[0].adjustments["person_exact"] == get_settings().person_exact_match_boost

    def test_empty_list(self):
        assert apply_adjustments([]) == []

    def test_sorted_by_final_score(self):
        ms = [
            RetrievedMemory(memory_id="a", content="x", memory_type="event", fusion_score=0.1),
            RetrievedMemory(memory_id="b", content="y", memory_type="event", fusion_score=0.9),
        ]
        out = apply_adjustments(ms, now=NOW)
        assert out[0].memory_id == "b"
