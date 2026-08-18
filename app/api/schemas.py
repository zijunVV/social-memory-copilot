"""API 请求/响应模型。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CreateSessionRequest(BaseModel):
    session_id: str | None = None
    initial_state: dict[str, Any] = Field(default_factory=dict)


class SessionResponse(BaseModel):
    session_id: str
    user_id: str
    state: dict[str, Any]
    event_count: int = 0


class MessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class MessageResponse(BaseModel):
    reply: str
    mode: str
    session_id: str
    trace: dict[str, Any]
    retrieval: dict[str, Any]
    memory_access: dict[str, Any] = Field(default_factory=dict)
    citations: list[dict[str, Any]]
    pending_action: dict[str, Any] | None = None
    state: dict[str, Any] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str = "0.1.0"


class ReadyResponse(BaseModel):
    status: str
    checks: dict[str, Any]


class ActionResponse(BaseModel):
    action_id: str
    status: str
    action_type: str
    result: dict[str, Any] | None = None
    error: str | None = None
