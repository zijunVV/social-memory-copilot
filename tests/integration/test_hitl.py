"""Human-in-the-Loop：未确认动作绝不执行。

这是本项目最重要的行为约束之一，所以从三个角度各测一遍：
仓储层状态机、执行器闸门、以及工具层"只提议不执行"。
"""

from __future__ import annotations

import pytest

from app.memory.actions import ActionRepository, InvalidTransition, ReminderRepository
from app.memory.repository import MemoryRepository
from app.memory.schemas import MemoryCreate
from app.observability.metrics import TurnTrace
from app.services.action_executor import ActionExecutor, NotConfirmed
from app.tools.deps import ToolDeps
from app.tools.toolset import build_tools

pytestmark = pytest.mark.integration


@pytest.fixture
def tools(db, user_a):
    return {f.__name__: f for f in build_tools(
        ToolDeps(session=db, user_id=user_a, session_id="s1", trace=TurnTrace("t", "s1", "u")))}


class TestToolsOnlyPropose:
    async def test_create_reminder_does_not_create_reminder(self, db, user_a, tools):
        res = await tools["create_reminder"](title="跟进 Lina 的内推", due_at="tomorrow")
        assert res["status"] == "awaiting_confirmation" and res["action_id"]
        assert await ReminderRepository(db).list(user_a) == []

    async def test_proposed_action_is_recorded(self, db, user_a, tools):
        res = await tools["create_reminder"](title="x")
        a = await ActionRepository(db).get(user_a, res["action_id"])
        assert a.status == "proposed"

    async def test_propose_memory_is_pending_not_confirmed(self, db, user_a, tools):
        res = await tools["propose_memory"](content="Lina 喜欢直接沟通", memory_type="preference")
        assert res["status"] == "awaiting_confirmation"
        mem = await MemoryRepository(db).get(user_a, res["memory_id"])
        assert mem.consent_status == "pending"

    async def test_pending_memory_not_retrievable(self, db, user_a, tools):
        await tools["propose_memory"](content="zzzsecret 待确认内容", memory_type="event")
        res = await tools["search_memory"](query="zzzsecret")
        assert res["memories"] == []

    async def test_invalid_due_date_returns_error_not_crash(self, db, user_a, tools):
        res = await tools["create_reminder"](title="x", due_at="某个不存在的时间")
        assert res["status"] == "error" and "hint" in res

    async def test_bad_memory_type_returns_structured_error(self, db, user_a, tools):
        res = await tools["propose_memory"](content="x", memory_type="gossip")
        assert res["status"] == "error" and "gossip" in res["message"]


class TestExecutorGate:
    async def test_cannot_execute_proposed_action(self, db, user_a):
        """核心断言：绕过 confirm 直接调 execute 必须失败。"""
        act = await ActionRepository(db).propose(user_a, "create_reminder", {"title": "x"})
        with pytest.raises(NotConfirmed):
            await ActionExecutor(db).execute(user_a, act.id)
        assert await ReminderRepository(db).list(user_a) == []

    async def test_cannot_execute_rejected_action(self, db, user_a):
        repo = ActionRepository(db)
        act = await repo.propose(user_a, "create_reminder", {"title": "x"})
        await repo.transition(user_a, act.id, "rejected")
        with pytest.raises(NotConfirmed):
            await ActionExecutor(db).execute(user_a, act.id)

    async def test_confirm_then_execute_creates_reminder(self, db, user_a):
        act = await ActionRepository(db).propose(
            user_a, "create_reminder", {"title": "跟进 Lina", "due_at": None})
        done = await ActionExecutor(db).confirm_and_execute(user_a, act.id)
        assert done.status == "executed"
        rems = await ReminderRepository(db).list(user_a)
        assert len(rems) == 1 and rems[0].title == "跟进 Lina"
        assert rems[0].source_action_id == act.id

    async def test_double_execution_blocked(self, db, user_a):
        act = await ActionRepository(db).propose(user_a, "create_reminder", {"title": "x"})
        ex = ActionExecutor(db)
        await ex.confirm_and_execute(user_a, act.id)
        with pytest.raises(InvalidTransition):
            await ex.confirm_and_execute(user_a, act.id)
        assert len(await ReminderRepository(db).list(user_a)) == 1

    async def test_reject_prevents_execution(self, db, user_a):
        act = await ActionRepository(db).propose(user_a, "create_reminder", {"title": "x"})
        await ActionExecutor(db).reject(user_a, act.id)
        assert await ReminderRepository(db).list(user_a) == []

    async def test_handler_failure_marks_failed_not_executed(self, db, user_a):
        act = await ActionRepository(db).propose(
            user_a, "delete_memory", {"memory_id": "does-not-exist"})
        done = await ActionExecutor(db).confirm_and_execute(user_a, act.id)
        assert done.status == "failed" and done.error

    async def test_send_message_is_never_executable(self, db, user_a):
        """MVP 不接外发渠道；即使确认了也只能落到 failed。"""
        act = await ActionRepository(db).propose(user_a, "send_message", {"to": "Lina"})
        done = await ActionExecutor(db).confirm_and_execute(user_a, act.id)
        assert done.status == "failed"

    async def test_unknown_action_type_fails_cleanly(self, db, user_a):
        act = await ActionRepository(db).propose(user_a, "launch_missiles", {})
        done = await ActionExecutor(db).confirm_and_execute(user_a, act.id)
        assert done.status == "failed" and "未知动作类型" in done.error


class TestDeleteAndConfirmViaAction:
    async def test_delete_memory_requires_confirmation(self, db, user_a):
        mem = await MemoryRepository(db).create(MemoryCreate(
            user_id=user_a, memory_type="event", content="待删除", consent_status="confirmed"))
        act = await ActionRepository(db).propose(user_a, "delete_memory", {"memory_id": mem.id})
        with pytest.raises(NotConfirmed):
            await ActionExecutor(db).execute(user_a, act.id)
        assert await MemoryRepository(db).get(user_a, mem.id) is not None

        done = await ActionExecutor(db).confirm_and_execute(user_a, act.id)
        assert done.status == "executed"
        assert await MemoryRepository(db).get(user_a, mem.id) is None

    async def test_confirm_memory_via_action(self, db, user_a):
        mem = await MemoryRepository(db).create(MemoryCreate(
            user_id=user_a, memory_type="event", content="待确认"))
        act = await ActionRepository(db).propose(user_a, "confirm_memory", {"memory_id": mem.id})
        done = await ActionExecutor(db).confirm_and_execute(user_a, act.id)
        assert done.status == "executed"
        assert (await MemoryRepository(db).get(user_a, mem.id)).consent_status == "confirmed"


class TestPendingRecovery:
    async def test_latest_proposed_found_across_sessions(self, db, user_a):
        """跨会话恢复：换了会话仍然能接上未决动作。"""
        repo = ActionRepository(db)
        await repo.propose(user_a, "create_reminder", {"title": "旧会话的提醒"}, session_id="old")
        found = await repo.latest_proposed(user_a)
        assert found is not None and found.payload["title"] == "旧会话的提醒"

    async def test_resolved_actions_not_returned_as_pending(self, db, user_a):
        repo = ActionRepository(db)
        act = await repo.propose(user_a, "create_reminder", {"title": "x"})
        await repo.transition(user_a, act.id, "rejected")
        assert await repo.latest_proposed(user_a) is None
