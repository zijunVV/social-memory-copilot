"""HITL 状态机的纯逻辑部分。"""

from __future__ import annotations

import pytest

from app.memory.actions import ALLOWED_TRANSITIONS, can_transition

TERMINAL = ("executed", "rejected", "failed")


class TestLegalTransitions:
    @pytest.mark.parametrize("src,dst", [
        ("proposed", "confirmed"), ("proposed", "rejected"),
        ("confirmed", "executed"), ("confirmed", "failed"),
    ])
    def test_allowed(self, src, dst):
        assert can_transition(src, dst) is True


class TestIllegalTransitions:
    def test_proposed_cannot_jump_to_executed(self):
        """最关键的一条：未经确认不能执行。"""
        assert can_transition("proposed", "executed") is False

    @pytest.mark.parametrize("state", TERMINAL)
    def test_terminal_states_are_final(self, state):
        assert ALLOWED_TRANSITIONS[state] == set()
        for dst in ("proposed", "confirmed", "executed", "rejected", "failed"):
            assert can_transition(state, dst) is False

    def test_rejected_cannot_be_revived(self):
        assert can_transition("rejected", "confirmed") is False

    def test_unknown_state_denies_everything(self):
        assert can_transition("bogus", "executed") is False


class TestReachability:
    def test_execution_only_reachable_through_confirmed(self):
        srcs = [s for s, dsts in ALLOWED_TRANSITIONS.items() if "executed" in dsts]
        assert srcs == ["confirmed"]

    def test_no_state_transitions_to_itself(self):
        for s, dsts in ALLOWED_TRANSITIONS.items():
            assert s not in dsts
