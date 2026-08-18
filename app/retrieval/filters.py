"""检索过滤条件。`user_id` 是必填字段，不给默认值 —— 想跳过隔离得先改类型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class RetrievalFilters:
    user_id: str
    person_ids: list[str] | None = None
    memory_types: list[str] | None = None
    time_start: datetime | None = None
    time_end: datetime | None = None
    #: 只检索用户已确认的记忆。pending / rejected 不参与检索，
    #: 否则"未确认的推断"会被当成事实喂给模型。
    consent_statuses: tuple[str, ...] = ("confirmed",)
    #: 是否包含已过期记忆（expires_at < now）。默认排除。
    include_expired: bool = False

    def __post_init__(self) -> None:
        if not self.user_id:
            raise ValueError("RetrievalFilters.user_id 不能为空：检索必须先做用户隔离")
