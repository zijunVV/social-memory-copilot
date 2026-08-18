"""主动检索决策 gate。"""

from __future__ import annotations

import pytest

from app.memory.schemas import RetrievalDecision
from app.retrieval.gate import GateContext, RuleRetrievalGate, classify_intent

CTX = GateContext(
    known_person_names={"lina tan": "p1", "lina": "p1", "marcus ng": "p2", "陈磊": "p3"},
    current_person_id="p1", current_person_name="Lina Tan",
)


@pytest.fixture
def gate():
    return RuleRetrievalGate()


class TestIntent:
    @pytest.mark.parametrize("text,expected", [
        ("你好", "greeting"), ("hi", "greeting"), ("谢谢", "greeting"),
        ("请记住 Lina 喜欢直接沟通", "memory_write"),
        ("我应该怎么重新联系她", "draft"),
        ("提醒我明天交周报", "task"),
        ("有哪些记忆", "meta"),
        ("Lina 之前答应过我什么", "recall"),
    ])
    def test_classification(self, text, expected):
        assert classify_intent(text) == expected

    def test_empty(self):
        assert classify_intent("") == "other"


class TestNoRetrieval:
    """不必要的检索是纯浪费，这些情况必须判 False。"""

    @pytest.mark.parametrize("text", ["你好", "Hi", "hello", "谢谢", "早上好", "ok"])
    def test_greetings_never_retrieve(self, gate, text):
        assert gate.decide(text, CTX).should_retrieve is False

    def test_explicit_memory_write_does_not_retrieve(self, gate):
        d = gate.decide("Lina 是我以前在新加坡的同事，她喜欢直接沟通。请记住。", CTX)
        assert d.should_retrieve is False
        assert "写入路径" in d.reason

    def test_meta_question_does_not_retrieve(self, gate):
        assert gate.decide("有哪些记忆", CTX).should_retrieve is False

    def test_pure_task_does_not_retrieve(self, gate):
        assert gate.decide("提醒我明天交周报", CTX).should_retrieve is False

    def test_short_contextless_does_not_retrieve(self, gate):
        assert gate.decide("今天天气", CTX).should_retrieve is False

    def test_substring_false_positive_guarded(self, gate):
        """"hi there" 不能因为含子串 "her" 就被当成代词指代。"""
        d = gate.decide("Hi there", CTX)
        assert d.should_retrieve is False


class TestMustRetrieve:
    def test_draft_request_always_retrieves(self, gate):
        d = gate.decide("Lina 上周说团队在招聘 AI 工程师，我应该怎么重新联系她？", CTX)
        assert d.should_retrieve is True
        assert d.person_filter == "p1"

    def test_draft_does_not_narrow_types_or_time(self, gate):
        """起草消息需要偏好（无时效）+ 事件，收窄会漏掉偏好导致语气推断失效。"""
        d = gate.decide("Lina 上周说团队在招聘，我该怎么重新联系她？", CTX)
        assert d.memory_types == [] and d.time_range is None

    @pytest.mark.parametrize("text", [
        "Lina 之前答应过我什么？", "上次和 Marcus 聊了什么", "她的沟通偏好是什么",
        "我以前跟陈磊说过什么", "what did Marcus say previously",
    ])
    def test_history_questions_retrieve(self, gate, text):
        assert gate.decide(text, CTX).should_retrieve is True

    def test_known_person_mention_retrieves(self, gate):
        assert gate.decide("Marcus Ng 最近在忙什么", CTX).should_retrieve is True


class TestPersonResolution:
    def test_exact_name_maps_to_person_id(self, gate):
        assert gate.decide("Marcus Ng 之前说过什么", CTX).person_filter == "p2"

    def test_pronoun_resolves_to_current_person(self, gate):
        d = gate.decide("她之前答应过我什么？", CTX)
        assert d.person_filter == "p1"

    def test_pronoun_without_current_person_is_none(self, gate):
        d = gate.decide("她之前答应过我什么？", GateContext(known_person_names={}))
        assert d.person_filter is None


class TestQueryRewrite:
    def test_strips_imperative_shell(self, gate):
        d = gate.decide("帮我看看 Lina 之前答应过什么", CTX)
        assert not d.rewritten_query.startswith("帮我")

    def test_injects_person_name(self, gate):
        d = gate.decide("她之前答应过我什么？", CTX)
        assert "lina" in d.rewritten_query.lower()

    def test_rewrite_never_empty_when_retrieving(self, gate):
        d = gate.decide("Lina 之前答应过我什么？", CTX)
        assert d.rewritten_query.strip()


class TestDecisionContract:
    def test_is_valid_schema(self, gate):
        assert isinstance(gate.decide("Lina 之前说过什么", CTX), RetrievalDecision)

    def test_always_has_reason(self, gate):
        for t in ["你好", "Lina 之前答应过什么", "提醒我明天交周报"]:
            assert gate.decide(t, CTX).reason

    def test_decided_by_is_rule(self, gate):
        assert gate.decide("你好", CTX).decided_by == "rule"

    def test_works_without_context(self, gate):
        assert gate.decide("你好").should_retrieve is False


class TestLlmGateFallback:
    async def test_falls_back_to_rules_on_llm_failure(self):
        from app.retrieval.gate import LlmRetrievalGate

        class Broken:
            async def complete_json(self, *a, **k):
                raise RuntimeError("模型超时")

        d = await LlmRetrievalGate(Broken()).decide("Lina 之前答应过我什么？", CTX)
        assert d.should_retrieve is True
        assert d.decided_by == "fallback"

    async def test_falls_back_on_malformed_json(self):
        from app.retrieval.gate import LlmRetrievalGate

        class Garbage:
            async def complete_json(self, *a, **k):
                return "not json at all"

        d = await LlmRetrievalGate(Garbage()).decide("你好", CTX)
        assert d.decided_by == "fallback"
