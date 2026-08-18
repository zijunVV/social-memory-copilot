"""结构化契约：RetrievalDecision / 记忆 schema / 工具入参校验 / 时间解析。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.memory.schemas import MemoryCreate, RetrievalDecision, RetrievedMemory, TimeRange
from app.tools.toolset import (
    CreateReminderArgs, DraftMessageArgs, ListRemindersArgs, MemoryIdArgs,
    ProposeMemoryArgs, SearchMemoryArgs, parse_due,
)


class TestRetrievalDecisionSchema:
    def test_minimal(self):
        assert RetrievalDecision(should_retrieve=False).should_retrieve is False

    def test_full_roundtrip(self):
        d = RetrievalDecision(
            should_retrieve=True, rewritten_query="Lina 招聘", person_filter="p1",
            memory_types=["event", "preference"], time_range=TimeRange(), reason="r",
            decided_by="llm",
        )
        assert RetrievalDecision(**d.model_dump()) == d

    def test_rejects_unknown_memory_type(self):
        with pytest.raises(ValidationError):
            RetrievalDecision(should_retrieve=True, memory_types=["nope"])

    def test_rejects_extra_fields(self):
        with pytest.raises(ValidationError):
            RetrievalDecision(should_retrieve=True, bogus=1)

    def test_decided_by_constrained(self):
        with pytest.raises(ValidationError):
            RetrievalDecision(should_retrieve=True, decided_by="vibes")


class TestMemoryCreate:
    def test_valid(self):
        assert MemoryCreate(user_id="u", memory_type="event", content="x").consent_status == "pending"

    def test_rejects_blank_content(self):
        with pytest.raises(ValidationError):
            MemoryCreate(user_id="u", memory_type="event", content="   ")

    def test_rejects_bad_type(self):
        with pytest.raises(ValidationError):
            MemoryCreate(user_id="u", memory_type="gossip", content="x")

    @pytest.mark.parametrize("field,value", [("importance", 1.5), ("confidence", -0.1)])
    def test_score_bounds(self, field, value):
        with pytest.raises(ValidationError):
            MemoryCreate(user_id="u", memory_type="event", content="x", **{field: value})


class TestRetrievedMemoryCitation:
    def test_citation_format(self):
        m = RetrievedMemory(memory_id="abcdef12-3456", content="x", memory_type="event")
        assert m.citation() == "[mem:abcdef12]"


class TestToolArgSchemas:
    def test_search_requires_query(self):
        with pytest.raises(ValidationError):
            SearchMemoryArgs(query="")

    def test_search_rejects_bad_memory_type(self):
        with pytest.raises(ValidationError):
            SearchMemoryArgs(query="x", memory_types=["bogus"])

    def test_search_top_k_bounds(self):
        with pytest.raises(ValidationError):
            SearchMemoryArgs(query="x", top_k=999)

    def test_propose_rejects_bad_type(self):
        with pytest.raises(ValidationError):
            ProposeMemoryArgs(content="x", memory_type="bogus")

    def test_propose_confidence_bounds(self):
        with pytest.raises(ValidationError):
            ProposeMemoryArgs(content="x", memory_type="event", confidence=2.0)

    def test_memory_id_required(self):
        with pytest.raises(ValidationError):
            MemoryIdArgs(memory_id="")

    def test_draft_requires_person(self):
        with pytest.raises(ValidationError):
            DraftMessageArgs(goal="x", person_name="")

    def test_reminder_requires_title(self):
        with pytest.raises(ValidationError):
            CreateReminderArgs(title="")

    def test_list_reminders_status_constrained(self):
        with pytest.raises(ValidationError):
            ListRemindersArgs(status="whatever")


class TestParseDue:
    @pytest.mark.parametrize("text", ["tomorrow", "明天", "下周", "next week", "+3d", "今天"])
    def test_relative_forms(self, text):
        assert parse_due(text) is not None

    def test_iso8601(self):
        assert parse_due("2026-09-01T10:00:00Z").year == 2026

    def test_naive_iso_gets_utc(self):
        assert parse_due("2026-09-01T10:00:00").tzinfo is not None

    @pytest.mark.parametrize("text", [None, "", "随便什么时候", "not a date"])
    def test_unparseable_returns_none_not_raises(self, text):
        assert parse_due(text) is None


class TestToolSignatures:
    """ADK 靠 inspect.signature 生成 function declaration，签名必须是显式参数。"""

    def test_tools_expose_explicit_parameters(self):
        import inspect

        from app.observability.metrics import TurnTrace
        from app.tools.deps import ToolDeps
        from app.tools.toolset import build_tools

        tools = build_tools(ToolDeps(session=None, user_id="u", session_id="s",
                                     trace=TurnTrace("t", "s", "u_x")))
        assert len(tools) == 8
        for f in tools:
            params = inspect.signature(f).parameters
            assert params, f"{f.__name__} 没有暴露参数，ADK 会生成空 schema"
            assert "kwargs" not in params

    def test_user_id_is_not_a_tool_parameter(self):
        """用户隔离的第一道防线：模型**无法表达**"查别人的数据"。"""
        import inspect

        from app.observability.metrics import TurnTrace
        from app.tools.deps import ToolDeps
        from app.tools.toolset import build_tools

        tools = build_tools(ToolDeps(session=None, user_id="u", session_id="s",
                                     trace=TurnTrace("t", "s", "u_x")))
        for f in tools:
            assert "user_id" not in inspect.signature(f).parameters

    def test_every_tool_has_docstring(self):
        from app.observability.metrics import TurnTrace
        from app.tools.deps import ToolDeps
        from app.tools.toolset import build_tools

        tools = build_tools(ToolDeps(session=None, user_id="u", session_id="s",
                                     trace=TurnTrace("t", "s", "u_x")))
        for f in tools:
            assert f.__doc__ and len(f.__doc__) > 40
