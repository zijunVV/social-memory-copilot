"""待确认动作与提醒的仓储 + 状态机。

状态机（唯一合法迁移路径）：

    proposed ──confirm──► confirmed ──execute──► executed
        │                                   └──► failed
        └──reject──► rejected

不变量：
- 只有 `proposed` 可以被 confirm 或 reject；
- 只有 `confirmed` 可以被 execute；
- `executed` / `rejected` / `failed` 是终态，不可再迁移。
`InvalidTransition` 会被 API 转成 409，被工具转成结构化错误。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import PendingAction, Reminder, utcnow

#: status -> 允许迁移到的 status 集合
ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "proposed": {"confirmed", "rejected"},
    "confirmed": {"executed", "failed"},
    "rejected": set(),
    "executed": set(),
    "failed": set(),
}


class InvalidTransition(Exception):
    def __init__(self, current: str, target: str) -> None:
        super().__init__(f"非法状态迁移: {current} -> {target}")
        self.current = current
        self.target = target


def can_transition(current: str, target: str) -> bool:
    return target in ALLOWED_TRANSITIONS.get(current, set())


class ActionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    async def propose(
        self,
        user_id: str,
        action_type: str,
        payload: dict[str, Any],
        *,
        session_id: str | None = None,
        hint: str | None = None,
    ) -> PendingAction:
        action = PendingAction(
            user_id=user_id, session_id=session_id, action_type=action_type,
            payload=payload, hint=hint, status="proposed",
        )
        self.s.add(action)
        await self.s.flush()
        return action

    async def get(self, user_id: str, action_id: str) -> PendingAction | None:
        stmt = select(PendingAction).where(
            PendingAction.user_id == user_id, PendingAction.id == action_id
        )
        return (await self.s.execute(stmt)).scalars().first()

    async def list(
        self, user_id: str, *, status: str | None = None, session_id: str | None = None
    ) -> list[PendingAction]:
        stmt = select(PendingAction).where(PendingAction.user_id == user_id)
        if status:
            stmt = stmt.where(PendingAction.status == status)
        if session_id:
            stmt = stmt.where(PendingAction.session_id == session_id)
        stmt = stmt.order_by(PendingAction.created_at.desc())
        return list((await self.s.execute(stmt)).scalars().all())

    async def latest_proposed(
        self, user_id: str, session_id: str | None = None
    ) -> PendingAction | None:
        """跨会话恢复用：拿最近一条未决动作，让"确认/取消"能接上。"""
        rows = await self.list(user_id, status="proposed", session_id=session_id)
        return rows[0] if rows else None

    async def transition(
        self,
        user_id: str,
        action_id: str,
        target: str,
        *,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> PendingAction:
        action = await self.get(user_id, action_id)
        if action is None:
            raise KeyError(action_id)
        if not can_transition(action.status, target):
            raise InvalidTransition(action.status, target)
        action.status = target
        if result is not None:
            action.result = result
        if error is not None:
            action.error = error
        if target in ("rejected", "executed", "failed"):
            action.resolved_at = utcnow()
        await self.s.flush()
        return action


class ReminderRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    async def create(
        self,
        user_id: str,
        title: str,
        *,
        due_at: datetime | None = None,
        person_id: str | None = None,
        notes: str | None = None,
        source_action_id: str | None = None,
    ) -> Reminder:
        r = Reminder(
            user_id=user_id, title=title, due_at=due_at, person_id=person_id,
            notes=notes, source_action_id=source_action_id, status="open",
        )
        self.s.add(r)
        await self.s.flush()
        return r

    async def list(
        self, user_id: str, *, status: str | None = "open", person_id: str | None = None
    ) -> list[Reminder]:
        stmt = select(Reminder).where(Reminder.user_id == user_id)
        if status:
            stmt = stmt.where(Reminder.status == status)
        if person_id:
            stmt = stmt.where(Reminder.person_id == person_id)
        return list((await self.s.execute(stmt.order_by(Reminder.created_at.desc()))).scalars().all())

    async def get(self, user_id: str, reminder_id: str) -> Reminder | None:
        stmt = select(Reminder).where(Reminder.user_id == user_id, Reminder.id == reminder_id)
        return (await self.s.execute(stmt)).scalars().first()
