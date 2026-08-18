"""Reranker 接口、真实现与降级。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.memory.schemas import RetrievedMemory
from app.reranking.base import BaseReranker, NoOpReranker
from app.reranking.factory import build_reranker
from app.reranking.heuristic import HeuristicReranker


def mem(mid, content, mtype="event", person=None):
    return RetrievedMemory(memory_id=mid, content=content, memory_type=mtype, person_name=person)


MEMS = lambda: [
    mem("m1", "团队招聘进展很慢"),
    mem("m2", "Lina 上周说团队正在招聘 AI 工程师", person="Lina"),
    mem("m3", "Marcus 喜欢先看数据", person="Marcus"),
]


class TestNoOp:
    def test_preserves_order(self):
        r = NoOpReranker().rerank("q", MEMS())
        assert [m.memory_id for m in r.memories] == ["m1", "m2", "m3"]
        assert r.reranker == "noop" and not r.degraded


class TestHeuristic:
    def test_promotes_best_match(self):
        r = HeuristicReranker().rerank("Lina 说团队在招聘 AI 工程师", MEMS())
        assert r.memories[0].memory_id == "m2"

    def test_person_exact_match_contributes(self):
        r = HeuristicReranker().rerank("Marcus 怎么样", MEMS())
        assert r.memories[0].adjustments["rr_person"] == 1.0

    def test_records_component_scores(self):
        r = HeuristicReranker().rerank("招聘", MEMS())
        assert {"rr_coverage", "rr_person", "rr_substring", "rr_prior"} <= set(
            r.memories[0].adjustments
        )

    def test_empty_input(self):
        assert HeuristicReranker().rerank("q", []).memories == []

    def test_sets_rerank_score(self):
        r = HeuristicReranker().rerank("招聘", MEMS())
        assert all(m.rerank_score is not None for m in r.memories)


class TestRankChangeTracking:
    def test_reports_moves(self):
        r = HeuristicReranker().rerank("Lina 招聘 AI 工程师", MEMS())
        assert r.moved_count > 0 and r.max_move > 0

    def test_records_latency(self):
        assert HeuristicReranker().rerank("q", MEMS()).latency_ms >= 0


class TestDegradation:
    def test_exception_falls_back_to_original_order(self):
        class Boom(BaseReranker):
            name = "boom"

            def _score(self, query, memories):
                raise RuntimeError("模型挂了")

        r = Boom().rerank("q", MEMS())
        assert r.degraded is True
        assert [m.memory_id for m in r.memories] == ["m1", "m2", "m3"]
        assert "degraded" in r.reranker and r.error

    def test_wrong_score_count_is_caught(self):
        class Short(BaseReranker):
            name = "short"

            def _score(self, query, memories):
                return [1.0]

        assert Short().rerank("q", MEMS()).degraded is True

    def test_rerank_never_raises(self):
        class Boom(BaseReranker):
            name = "boom"

            def _score(self, query, memories):
                raise ValueError("x")

        Boom().rerank("q", MEMS())  # 不抛异常即通过


class TestFactory:
    def test_noop(self):
        assert build_reranker("noop").name == "noop"

    def test_heuristic(self):
        assert build_reranker("heuristic").name == "heuristic"

    def test_unavailable_cross_encoder_degrades_to_heuristic(self):
        """模型拉不到时必须降级，而不是让整个服务起不来。

        单测在 HF 离线模式下运行（见 tests/unit/conftest.py），
        所以这里走的是真实的失败-降级路径，不是 mock 出来的。
        """
        r = build_reranker("cross_encoder")
        assert r.name in ("heuristic", "noop")

    def test_unknown_kind_still_returns_usable_reranker(self):
        assert isinstance(build_reranker("nonexistent"), BaseReranker)
