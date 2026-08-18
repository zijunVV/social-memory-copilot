"""待确认动作的执行器 —— **系统里唯一会产生副作用的地方**。

结构性保证
----------
工具层（`app/tools/toolset.py`）只会把动作写成 `proposed`，它没有任何代码路径
能创建提醒、删除记忆或修改联系人。真正的写操作只存在于本文件的 `_HANDLERS` 里，
而 `execute()` 的第一件事就是断言 action 处于 `confirmed`。

所以"未确认动作不会执行"不依赖模型听不听话，也不依赖 prompt 写得好不好，
而是由代码结构保证的。`tests/integration/test_hitl.py` 会直接尝试执行一个
proposed 动作并断言它被拒绝。

`send_message` 登记为一个**永远不会被执行**的动作类型：MVP 不接任何外发渠道，
留在这里是为了让"未来的外发动作也必须走确认"这条约束从第一天就成立。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Awaitable, Callable

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import PendingAction
from app.memory.actions import ActionRepository, InvalidTransition, ReminderRepository
from app.memory.repository import MemoryRepository, PersonRepository
from app.observability.logging import get_logger

log = get_logger("executor")


class NotConfirmed(Exception):
    """试图执行一个未被用户确认的动作。"""


async def _exec_create_reminder(s: AsyncSession, a: PendingAction) -> dict[str, Any]:
    p = a.payload or {}
    due = None
    if p.get("due_at"):
        due = datetime.fromisoformat(p["due_at"])
    person_id = p.get("person_id")
    if person_id:  # 越权保护：引用的 person 必须属于同一 user
        if await PersonRepository(s).get(a.user_id, person_id) is None:
            person_id = None
    r = await ReminderRepository(s).create(
        a.user_id, title=p["title"], due_at=due, person_id=person_id,
        notes=p.get("notes"), source_action_id=a.id,
    )
    return {"reminder_id": r.id, "title": r.title,
            "due_at": r.due_at.isoformat() if r.due_at else None}


async def _exec_confirm_memory(s: AsyncSession, a: PendingAction) -> dict[str, Any]:
    mem = await MemoryRepository(s).set_consent(a.user_id, a.payload["memory_id"], "confirmed")
    if mem is None:
        raise KeyError("记忆不存在或不属于该用户")
    return {"memory_id": mem.id, "consent_status": mem.consent_status}


async def _exec_delete_memory(s: AsyncSession, a: PendingAction) -> dict[str, Any]:
    ok = await MemoryRepository(s).delete(a.user_id, a.payload["memory_id"])
    if not ok:
        raise KeyError("记忆不存在或不属于该用户")
    return {"memory_id": a.payload["memory_id"], "deleted": True}


async def _exec_update_person(s: AsyncSession, a: PendingAction) -> dict[str, Any]:
    p = await PersonRepository(s).update_notes(a.user_id, a.payload["person_id"], a.payload.get("notes", ""))
    if p is None:
        raise KeyError("联系人不存在或不属于该用户")
    return {"person_id": p.id, "notes": p.notes}


async def _exec_send_message(s: AsyncSession, a: PendingAction) -> dict[str, Any]:
    raise NotImplementedError(
        "MVP 不接任何外发渠道。draft_message 只产出草稿，发送动作留作未来扩展点。"
    )


_HANDLERS: dict[str, Callable[[AsyncSession, PendingAction], Awaitable[dict[str, Any]]]] = {
    "create_reminder": _exec_create_reminder,
    "confirm_memory": _exec_confirm_memory,
    "delete_memory": _exec_delete_memory,
    "update_person": _exec_update_person,
    "send_message": _exec_send_message,
}


class ActionExecutor:
    def __init__(self, session: AsyncSession) -> None:
        self.s = session
        self.actions = ActionRepository(session)

    async def confirm_and_execute(self, user_id: str, action_id: str) -> PendingAction:
        """用户确认 → 立即执行。两步都在同一个事务里，失败落 `failed` 状态。"""
        await self.actions.transition(user_id, action_id, "confirmed")
        return await self.execute(user_id, action_id)

    async def reject(self, user_id: str, action_id: str) -> PendingAction:
        return await self.actions.transition(user_id, action_id, "rejected")

    async def execute(self, user_id: str, action_id: str) -> PendingAction:
        action = await self.actions.get(user_id, action_id)
        if action is None:
            raise KeyError(action_id)
        # ---- 唯一的执行闸门 ----
        if action.status != "confirmed":
            raise NotConfirmed(
                f"动作 {action_id} 当前状态是 {action.status}，只有 confirmed 才能执行"
            )
        handler = _HANDLERS.get(action.action_type)
        if handler is None:
            return await self.actions.transition(
                user_id, action_id, "failed", error=f"未知动作类型 {action.action_type}"
            )
        try:
            result = await handler(self.s, action)
        except Exception as exc:
            log.warning("action_failed", action_type=action.action_type, error=str(exc)[:200])
            return await self.actions.transition(
                user_id, action_id, "failed", error=f"{type(exc).__name__}: {exc}"[:500]
            )
        log.info("action_executed", action_type=action.action_type, action_id=action_id[:8])
        return await self.actions.transition(user_id, action_id, "executed", result=result)
