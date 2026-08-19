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


class TestMemoryAccessReporting:
    """记忆来源的如实上报。

    起因是一个线上观察：问「我的记忆里关于 Lina 有什么」时，UI 显示
    「未触发检索」，但回复里引用了 20 条记忆。原因是 gate 判为 meta 意图
    不跑混合检索，而 Agent 自己调了 get_person_context —— 行为是对的，
    但只报 gate 的结论会让人以为记忆没被读过，且引用面板是空的（点不到）。
    """

    async def test_person_context_tool_records_citations(self, db, user_a, seeded):
        from app.observability.metrics import TurnTrace
        from app.tools.deps import ToolDeps
        from app.tools.toolset import build_tools

        deps = ToolDeps(session=db, user_id=user_a, session_id="s", trace=TurnTrace("t", "s", "u"))
        tools = {f.__name__: f for f in build_tools(deps)}
        res = await tools["get_person_context"](person_name="Lina Tan")
        assert res["status"] == "ok" and res["memory_count"] > 0
        assert res["citations"], "get_person_context 必须返回可溯源的引用标记"
        assert deps.trace.selected_memory_ids, "必须登记到 trace，否则 UI 引用面板是空的"
        assert deps.last_memories, "必须登记到本轮上下文，否则 draft_message 会误报未检索"
        assert deps.trace.memory_source == "tool:get_person_context"

    async def test_person_context_marks_untrusted(self, db, user_a, seeded):
        from app.observability.metrics import TurnTrace
        from app.tools.deps import ToolDeps
        from app.tools.toolset import build_tools

        deps = ToolDeps(session=db, user_id=user_a, session_id="s", trace=TurnTrace("t", "s", "u"))
        tools = {f.__name__: f for f in build_tools(deps)}
        assert "不可信" in (await tools["get_person_context"](person_name="Lina Tan"))["note"]

    async def test_memory_access_separates_pipeline_from_tool(self, db, user_a, seeded):
        """gate 未触发预检索时，若工具读了记忆，memory_access 必须如实反映。"""
        from app.memory.schemas import RetrievalDecision
        from app.observability.metrics import TurnTrace
        from app.memory.schemas import RetrievedMemory
        from app.services.orchestrator import TurnResult

        r = TurnResult(
            reply="x", trace=TurnTrace("t", "s", "u"),
            decision=RetrievalDecision(should_retrieve=False, reason="meta"),
            memory_context=None,
            tool_memories=[RetrievedMemory(memory_id="m1", content="c", memory_type="event")],
        )
        d = r.to_dict()
        assert d["retrieval"]["should_retrieve"] is False
        assert d["memory_access"]["total"] == 1
        assert d["memory_access"]["via_tool"] == 1
        assert d["memory_access"]["via_pipeline"] == 0
        assert len(d["citations"]) == 1, "工具读到的记忆也必须出现在引用面板里"

    async def test_no_memory_access_reported_when_truly_none(self, db, user_a, seeded):
        r = await Orchestrator(db).handle_turn(user_a, "s-greet", "你好", state={})
        assert r.to_dict()["memory_access"]["total"] == 0


class TestPronounResolutionAcrossToolPaths:
    """代词消解必须跨"工具读记忆"这条路径也成立。

    线上观察到的断链：上一轮问「我的记忆里关于 Lina 有什么」，gate 判 meta
    不跑混合检索，Agent 自己调 get_person_context —— 于是 current_person_id
    从未被写入；下一轮说「她之前答应过我什么」无从消解，
    检索退化成把**所有人**的承诺捞一遍（实测引用横跨 7 个人物）。
    """

    @staticmethod
    def _policy(last_user, has_tool, results):
        from app.models.llm import call_turn, text_turn

        if has_tool:
            return text_turn("好的。")
        if "记忆里关于" in last_user:
            return call_turn("get_person_context", {"person_name": "Lina Tan"})
        return call_turn("search_memory", {"query": last_user})  # 刻意不传 person_name

    async def test_tool_read_sets_current_person(self, db, user_a, seeded):
        from app.models.llm import PolicyLlm
        from app.tools.deps import StateKeys

        m = PolicyLlm(model="policy-p", policy=self._policy)
        r = await Orchestrator(db).handle_turn(
            user_a, "s-p1", "我的记忆里关于 Lina 有什么？", state={}, model_override=m)
        assert r.state.get(StateKeys.CURRENT_PERSON_ID), "工具读到的记忆也必须更新当前联系人"
        assert r.state.get(StateKeys.CURRENT_PERSON_NAME) == "Lina Tan"

    async def test_pronoun_resolves_after_tool_only_turn(self, db, user_a, seeded):
        from app.models.llm import PolicyLlm

        m = PolicyLlm(model="policy-p", policy=self._policy)
        orc = Orchestrator(db)
        r1 = await orc.handle_turn(user_a, "s-p2", "我的记忆里关于 Lina 有什么？",
                                   state={}, model_override=m)
        r2 = await orc.handle_turn(user_a, "s-p2", "她之前答应过我什么？",
                                   state=r1.state, model_override=m)
        assert r2.decision.person_filter, "代词未被消解"
        assert "代词消解" in r2.decision.reason

    async def test_citations_stay_on_one_person(self, db, user_a, seeded):
        """模型没传 person_name 时也不能把所有人的承诺混进引用。"""
        from app.models.llm import PolicyLlm

        m = PolicyLlm(model="policy-p", policy=self._policy)
        orc = Orchestrator(db)
        r1 = await orc.handle_turn(user_a, "s-p3", "我的记忆里关于 Lina 有什么？",
                                   state={}, model_override=m)
        r2 = await orc.handle_turn(user_a, "s-p3", "她之前答应过我什么？",
                                   state=r1.state, model_override=m)
        people = {c["person_name"] for c in r2.to_dict()["citations"] if c["person_name"]}
        assert people <= {"Lina Tan"}, f"引用混入了其他人物: {people}"

    async def test_explicit_person_overrides_default(self, db, user_a, seeded):
        """显式指定联系人时，以模型给的为准，不被默认过滤覆盖。"""
        from app.observability.metrics import TurnTrace
        from app.tools.deps import ToolDeps
        from app.tools.toolset import build_tools
        from app.memory.repository import PersonRepository

        lina = await PersonRepository(db).find_by_name(user_a, "Lina Tan")
        deps = ToolDeps(session=db, user_id=user_a, session_id="s", trace=TurnTrace("t", "s", "u"))
        deps.default_person_id = lina.id
        deps.default_person_name = "Lina Tan"
        tools = {f.__name__: f for f in build_tools(deps)}
        res = await tools["search_memory"](query="承诺", person_name="Marcus Ng", top_k=10)
        assert "applied_person_filter" not in res
        assert all(m["person_name"] in (None, "Marcus Ng") for m in res["memories"])

    async def test_default_filter_is_reported_transparently(self, db, user_a, seeded):
        from app.observability.metrics import TurnTrace
        from app.tools.deps import ToolDeps
        from app.tools.toolset import build_tools
        from app.memory.repository import PersonRepository

        lina = await PersonRepository(db).find_by_name(user_a, "Lina Tan")
        deps = ToolDeps(session=db, user_id=user_a, session_id="s", trace=TurnTrace("t", "s", "u"))
        deps.default_person_id, deps.default_person_name = lina.id, "Lina Tan"
        tools = {f.__name__: f for f in build_tools(deps)}
        res = await tools["search_memory"](query="承诺", top_k=10)
        assert res["applied_person_filter"] == "Lina Tan", "默认过滤必须如实上报，不能静默生效"


class TestEventAnaphora:
    """事件指代：「提醒我把**这件事**做掉」里的「这件事」。

    这是评测里三次全败的场景。人物指代（她/他 → 当前联系人）早就打通，
    事件指代一直没做，模型只能反问「"这件事"我还不清楚是指什么」。
    """

    async def test_topic_captured_from_actionable_memory(self, db, user_a, seeded):
        from app.tools.deps import StateKeys

        r = await Orchestrator(db).handle_turn(
            user_a, "s-t1", "我之前答应过 Marcus 什么？", state={})
        assert r.state.get(StateKeys.LAST_TOPIC), "没有记住这一轮谈的是哪件事"
        assert r.state.get(StateKeys.LAST_TOPIC_ID)

    async def test_topic_prefers_actionable_types(self, db, user_a):
        """「这件事」只能指能做的事，不能指「某人喜欢直接沟通」这种偏好。"""
        from app.memory.schemas import RetrievedMemory
        from app.services.orchestrator import _track_current_topic
        from app.tools.deps import StateKeys

        st = {}
        _track_current_topic(st, [
            RetrievedMemory(memory_id="p1", content="Lina 喜欢直接沟通", memory_type="preference"),
            RetrievedMemory(memory_id="c1", content="我答应给 Marcus 演示引用溯源",
                            memory_type="commitment"),
        ])
        assert st[StateKeys.LAST_TOPIC] == "我答应给 Marcus 演示引用溯源"

    async def test_topic_ignored_when_nothing_actionable(self, db, user_a):
        from app.memory.schemas import RetrievedMemory
        from app.services.orchestrator import _track_current_topic
        from app.tools.deps import StateKeys

        st = {}
        _track_current_topic(st, [
            RetrievedMemory(memory_id="p1", content="Lina 喜欢直接沟通", memory_type="preference"),
        ])
        assert StateKeys.LAST_TOPIC not in st

    async def test_instruction_tells_model_how_to_use_topic(self, db, user_a):
        """光把内容摆进 prompt 不够，必须显式说明「用户说这件事时指的就是它」。"""
        from app.services.orchestrator import Orchestrator
        from app.tools.deps import StateKeys

        summary = Orchestrator._state_summary({
            StateKeys.LAST_TOPIC: "我答应给 Marcus 演示引用溯源",
            StateKeys.LAST_TOPIC_ID: "abc12345-0000",
        })
        assert "上一轮谈到的事" in summary
        assert "这件事" in summary
        assert "不要反问" in summary
        assert "[mem:abc12345]" in summary

    async def test_topic_survives_into_next_turn(self, db, user_a, seeded):
        from app.tools.deps import StateKeys

        orc = Orchestrator(db)
        r1 = await orc.handle_turn(user_a, "s-t2", "我之前答应过 Marcus 什么？", state={})
        r2 = await orc.handle_turn(user_a, "s-t2", "提醒我这周把这件事做掉", state=r1.state)
        assert r2.state.get(StateKeys.LAST_TOPIC) == r1.state.get(StateKeys.LAST_TOPIC), \
            "第二轮不该把上一轮的话题冲掉"
