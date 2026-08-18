"""多轮对话与跨会话恢复（编排层）。"""

from __future__ import annotations

import pytest

from app.memory.actions import ReminderRepository
from app.memory.repository import MemoryRepository
from app.memory.schemas import MemoryCreate
from app.services.orchestrator import Orchestrator
from app.tools.deps import StateKeys

pytestmark = pytest.mark.integration


@pytest.fixture
async def seeded(db, user_a):
    await MemoryRepository(db).create_many([
        MemoryCreate(user_id=user_a, memory_type="preference",
                     content="Lina 喜欢直接沟通，不喜欢寒暄", person_name="Lina Tan",
                     consent_status="confirmed", importance=0.9),
        MemoryCreate(user_id=user_a, memory_type="event",
                     content="Lina 上周说团队正在招聘 AI 工程师", person_name="Lina Tan",
                     consent_status="confirmed", importance=0.9),
        MemoryCreate(user_id=user_a, memory_type="commitment",
                     content="我答应过 Marcus 演示引用溯源怎么做", person_name="Marcus Ng",
                     consent_status="confirmed", importance=0.9),
    ])
    await db.flush()


class TestMultiTurn:
    async def test_greeting_then_recall(self, db, user_a, seeded):
        orc = Orchestrator(db)
        state = {}
        r1 = await orc.handle_turn(user_a, "s1", "你好", state=state)
        assert r1.decision.should_retrieve is False
        r2 = await orc.handle_turn(user_a, "s1", "Lina 之前说过什么？", state=r1.state)
        assert r2.decision.should_retrieve is True and r2.memory_context.memories

    async def test_current_person_tracked_in_state(self, db, user_a, seeded):
        orc = Orchestrator(db)
        r = await orc.handle_turn(user_a, "s1", "Lina 之前说过什么？", state={})
        assert r.state[StateKeys.CURRENT_PERSON_NAME] == "Lina Tan"

    async def test_pronoun_resolved_from_state(self, db, user_a, seeded):
        orc = Orchestrator(db)
        r1 = await orc.handle_turn(user_a, "s1", "Lina 之前说过什么？", state={})
        r2 = await orc.handle_turn(user_a, "s1", "她之前答应过我什么？", state=r1.state)
        assert r2.decision.person_filter == r1.state[StateKeys.CURRENT_PERSON_ID]

    async def test_draft_uses_person_preference_for_tone(self, db, user_a, seeded):
        orc = Orchestrator(db)
        r = await orc.handle_turn(
            user_a, "s1", "Lina 上周说团队在招聘 AI 工程师，我应该怎么重新联系她？", state={})
        assert "direct" in r.reply or "直接说重点" in r.reply
        assert "[mem:" in r.reply

    async def test_citations_present_when_retrieved(self, db, user_a, seeded):
        r = await Orchestrator(db).handle_turn(user_a, "s1", "我之前答应过 Marcus 什么？", state={})
        assert r.memory_context.memories
        assert any("Marcus" in (m.person_name or "") for m in r.memory_context.memories)


class TestHitlConversationFlow:
    async def test_propose_then_confirm_in_dialogue(self, db, user_a, seeded):
        orc = Orchestrator(db)
        r1 = await orc.handle_turn(user_a, "s1", "提醒我下周跟进 Lina 的内推", state={})
        assert r1.pending_action and await ReminderRepository(db).list(user_a) == []

        r2 = await orc.handle_turn(user_a, "s1", "确认", state=r1.state)
        assert r2.mode == "hitl_confirm"
        assert len(await ReminderRepository(db).list(user_a)) == 1

    async def test_propose_then_cancel(self, db, user_a, seeded):
        orc = Orchestrator(db)
        r1 = await orc.handle_turn(user_a, "s1", "提醒我下周跟进 Lina", state={})
        r2 = await orc.handle_turn(user_a, "s1", "取消", state=r1.state)
        assert r2.mode == "hitl_reject"
        assert await ReminderRepository(db).list(user_a) == []

    async def test_amend_keeps_task_context(self, db, user_a, seeded):
        """"改成明天" 应该改参数续跑，而不是重启整个任务。"""
        orc = Orchestrator(db)
        r1 = await orc.handle_turn(user_a, "s1", "提醒我下周跟进 Lina 的内推", state={})
        title = r1.pending_action["preview"]["title"]
        r2 = await orc.handle_turn(user_a, "s1", "改成明天", state=r1.state)
        assert r2.mode == "hitl_amend"
        assert r2.pending_action["preview"]["title"] == title

        r3 = await orc.handle_turn(user_a, "s1", "确认", state=r2.state)
        assert r3.mode == "hitl_confirm"
        rems = await ReminderRepository(db).list(user_a)
        assert len(rems) == 1 and rems[0].title == title

    async def test_memory_proposal_then_rejection(self, db, user_a, seeded):
        orc = Orchestrator(db)
        r = await orc.handle_turn(
            user_a, "s1", "请记住 Priya 喜欢异步沟通", state={})
        pending = await MemoryRepository(db).list(user_a, consent_status="pending")
        assert pending
        await MemoryRepository(db).set_consent(user_a, pending[0].id, "rejected")
        assert (await MemoryRepository(db).get(user_a, pending[0].id)).consent_status == "rejected"


class TestCrossSessionRecovery:
    async def test_pending_action_resumable_in_new_session(self, db, user_a, seeded):
        """换一个 session_id，"确认"仍然接得上上一个会话的未决动作。"""
        orc = Orchestrator(db)
        r1 = await orc.handle_turn(user_a, "session-one", "提醒我下周跟进 Lina", state={})
        assert r1.pending_action
        r2 = await orc.handle_turn(user_a, "session-two", "确认", state={})
        assert r2.mode == "hitl_confirm"
        assert len(await ReminderRepository(db).list(user_a)) == 1

    async def test_long_term_memory_survives_new_session(self, db, user_a, seeded):
        """长期记忆在库里，新会话照样能检索到 —— 这是长期记忆与短期状态的分界。"""
        orc = Orchestrator(db)
        r = await orc.handle_turn(user_a, "brand-new-session", "Lina 的沟通偏好是什么？", state={})
        assert any("直接沟通" in m.content for m in r.memory_context.memories)


class TestTraceCompleteness:
    async def test_trace_records_decision_and_latency(self, db, user_a, seeded):
        r = await Orchestrator(db).handle_turn(user_a, "s1", "Lina 之前说过什么？", state={})
        d = r.trace.to_dict()
        assert d["retrieval_decision"]["should_retrieve"] is True
        assert d["latencies_ms"]["total_ms"] > 0
        assert d["counts"]["lexical"] > 0 and d["counts"]["vector"] > 0
        assert d["selected_memory_ids"]

    async def test_trace_records_tool_calls(self, db, user_a, seeded):
        r = await Orchestrator(db).handle_turn(user_a, "s1", "提醒我下周跟进 Lina", state={})
        assert any(c["tool"] == "create_reminder" for c in r.trace.tool_calls)
