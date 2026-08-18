"""RRF 融合。"""

from __future__ import annotations

from app.retrieval.fusion import reciprocal_rank_fusion as rrf


class TestRrfMath:
    def test_score_is_sum_of_reciprocal_ranks(self):
        out = rrf([("a", 9.0)], [("a", 0.9)], k=60)
        assert out[0].fusion_score == round(1 / 61 + 1 / 61, 8)

    def test_single_route_only(self):
        out = rrf([("a", 1.0), ("b", 0.5)], [], k=60)
        assert [h.memory_id for h in out] == ["a", "b"]
        assert out[0].vector_rank is None

    def test_empty_both(self):
        assert rrf([], [], k=60) == []


class TestRankAgreement:
    def test_doc_in_both_routes_beats_single_route_leader(self):
        """RRF 的核心价值：两路都认可的文档，胜过只有一路排第一的文档。"""
        out = rrf([("both", 1.0), ("lex_only", 0.9)], [("vec_only", 0.99), ("both", 0.9)], k=60)
        assert out[0].memory_id == "both"

    def test_larger_k_flattens_rank_advantage(self):
        small = rrf([("a", 1)], [("b", 1)], k=1)
        large = rrf([("a", 1)], [("b", 1)], k=1000)
        assert (small[0].fusion_score - small[1].fusion_score) >= (
            large[0].fusion_score - large[1].fusion_score
        )


class TestExplainability:
    def test_preserves_per_route_ranks_and_scores(self):
        out = rrf([("a", 9.0), ("b", 5.0)], [("b", 0.8)], k=60)
        by_id = {h.memory_id: h for h in out}
        assert by_id["b"].lexical_rank == 2 and by_id["b"].lexical_score == 5.0
        assert by_id["b"].vector_rank == 1 and by_id["b"].vector_score == 0.8
        assert by_id["a"].vector_rank is None

    def test_contributions_recorded(self):
        out = rrf([("a", 1.0)], [("a", 1.0)], k=60)
        assert set(out[0].contributions) == {"lexical", "vector"}

    def test_deterministic_tie_break(self):
        """同分时按 memory_id 排序，保证评测可复现。"""
        a = [h.memory_id for h in rrf([("z", 1), ("a", 1)], [("a", 1), ("z", 1)], k=60)]
        b = [h.memory_id for h in rrf([("z", 1), ("a", 1)], [("a", 1), ("z", 1)], k=60)]
        assert a == b


class TestWeightsAndTopK:
    def test_top_k_truncates(self):
        assert len(rrf([("a", 1), ("b", 1), ("c", 1)], [], k=60, top_k=2)) == 2

    def test_weights_shift_balance(self):
        out = rrf([("lex", 1.0)], [("vec", 1.0)], k=60, weights=(2.0, 1.0))
        assert out[0].memory_id == "lex"
