"""工具依赖容器 + 会话状态 key。

`user_id` 放在 deps 里，**不是**工具参数 —— 模型没有任何途径去指定别的用户。
这是用户隔离的第一道也是最强的一道防线：越权不是"被拒绝"，而是"不可表达"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.observability.metrics import TurnTrace


class StateKeys:
    """ADK Session State 的 key 约定（短期记忆）。"""

    CURRENT_PERSON_ID = "current_person_id"
    CURRENT_PERSON_NAME = "current_person_name"
    CURRENT_GOAL = "current_goal"
    CURRENT_DRAFT = "current_draft"
    PENDING_ACTION_ID = "pending_action_id"
    PENDING_MEMORY_IDS = "pending_memory_ids"
    LAST_TOOL_CALLS = "last_tool_calls"
    LAST_RETRIEVAL = "last_retrieval"
    #: 上一轮谈到的「那件事」（承诺/事件的原文摘要 + memory_id）。
    #: 用于消解事件指代：「提醒我把**这件事**做掉」里的「这件事」。
    LAST_TOPIC = "last_topic"
    LAST_TOPIC_ID = "last_topic_id"
    OPEN_REMINDER_COUNT = "open_reminder_count"


@dataclass
class ToolDeps:
    session: AsyncSession
    user_id: str
    session_id: str
    trace: TurnTrace
    #: 本轮已检索到的记忆（draft_message 复用，避免重复检索）
    last_memories: list[Any] = field(default_factory=list)
    #: gate 解析出的当前人物（含代词消解结果）。
    #: 模型调 search_memory 时若没显式给 person_name，就用它兜底 ——
    #: 否则「她之前答应过我什么」会退化成把所有人的承诺捞一遍。
    default_person_id: str | None = None
    default_person_name: str | None = None
