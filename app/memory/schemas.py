"""长期记忆 / 检索结果 / 检索决策的 Pydantic 契约。工具 I/O 与 API 共用这一套。"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MemoryType = Literal[
    "person_profile", "preference", "relationship",
    "event", "commitment", "interaction_summary",
]
ConsentStatus = Literal["pending", "confirmed", "rejected"]
SourceType = Literal["user_explicit", "agent_inferred", "seed", "import"]
ActionStatus = Literal["proposed", "confirmed", "rejected", "executed", "failed"]
ActionType = Literal[
    "create_reminder", "confirm_memory", "delete_memory", "update_person", "send_message"
]


class MemoryCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, max_length=128)
    memory_type: MemoryType
    content: str = Field(min_length=1, max_length=4000)
    person_id: str | None = None
    person_name: str | None = Field(default=None, max_length=200)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    source_type: SourceType = "user_explicit"
    source_reference: str | None = Field(default=None, max_length=512)
    consent_status: ConsentStatus = "pending"
    occurred_at: datetime | None = None
    expires_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("content 不能为空白")
        return v


class MemoryRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    person_id: str | None
    person_name: str | None = None
    memory_type: MemoryType
    content: str
    normalized_content: str
    importance: float
    confidence: float
    source_type: str
    source_reference: str | None
    consent_status: ConsentStatus
    created_at: datetime
    occurred_at: datetime | None
    expires_at: datetime | None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedMemory(BaseModel):
    """一条检索结果。每一路的名次和分数都保留，便于解释和评测。"""

    memory_id: str
    content: str
    memory_type: MemoryType
    person_id: str | None = None
    person_name: str | None = None
    importance: float = 0.5
    confidence: float = 0.8
    occurred_at: datetime | None = None
    consent_status: ConsentStatus = "confirmed"

    lexical_rank: int | None = None
    lexical_score: float | None = None
    vector_rank: int | None = None
    vector_score: float | None = None
    fusion_score: float = 0.0
    rerank_score: float | None = None
    adjustments: dict[str, float] = Field(default_factory=dict)
    final_score: float = 0.0

    def citation(self) -> str:
        return f"[mem:{self.memory_id[:8]}]"


class TimeRange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: datetime | None = None
    end: datetime | None = None


class RetrievalDecision(BaseModel):
    """主动检索的结构化决策。写进 trace，单独评测。"""

    model_config = ConfigDict(extra="forbid")

    should_retrieve: bool
    rewritten_query: str = ""
    person_filter: str | None = None
    memory_types: list[MemoryType] = Field(default_factory=list)
    time_range: TimeRange | None = None
    reason: str = ""
    #: rule | llm | fallback —— 决策由谁做出，失败时是否降级
    decided_by: Literal["rule", "llm", "fallback"] = "rule"


class MemoryContext(BaseModel):
    """交给 Agent 的记忆上下文。渲染时会加不可信边界。"""

    decision: RetrievalDecision
    memories: list[RetrievedMemory] = Field(default_factory=list)
    reranker_used: str | None = None
    latencies_ms: dict[str, float] = Field(default_factory=dict)
    #: 每一路的召回条数：lexical / vector / fused / final
    counts: dict[str, int] = Field(default_factory=dict)

    def citations(self) -> list[str]:
        return [m.memory_id for m in self.memories]


class PendingActionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    session_id: str | None
    action_type: ActionType
    payload: dict[str, Any]
    status: ActionStatus
    hint: str | None
    result: dict[str, Any] | None
    error: str | None
    created_at: datetime
    resolved_at: datetime | None


class ReminderRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    person_id: str | None
    title: str
    notes: str | None
    due_at: datetime | None
    status: str
    source_action_id: str | None
    created_at: datetime


class PersonRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    display_name: str
    normalized_name: str
    aliases: list[str] = Field(default_factory=list)
    notes: str | None = None
