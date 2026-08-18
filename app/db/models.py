"""SQLAlchemy 2.x ORM 模型。"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON, BigInteger, Boolean, DateTime, Float, ForeignKey, Index, Integer,
    String, Text, UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.config import get_settings

EMBEDDING_DIM = get_settings().embedding_dim

MEMORY_TYPES = (
    "person_profile", "preference", "relationship",
    "event", "commitment", "interaction_summary",
)
CONSENT_STATUSES = ("pending", "confirmed", "rejected")
ACTION_STATUSES = ("proposed", "confirmed", "rejected", "executed", "failed")


def _uuid() -> str:
    return str(uuid.uuid4())


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSONB, list[str]: ARRAY(String)}


class Person(Base):
    __tablename__ = "persons"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(200), nullable=False)
    #: 归一化后的名字，用于人名精确匹配（小写、去空白、全角转半角）
    normalized_name: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    aliases: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)
    notes: Mapped[str | None] = mapped_column(Text, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    memories: Mapped[list["Memory"]] = relationship(back_populates="person")

    __table_args__ = (
        UniqueConstraint("user_id", "normalized_name", name="uq_person_user_name"),
    )


class Memory(Base):
    __tablename__ = "memories"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    person_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("persons.id", ondelete="SET NULL"), nullable=True, index=True
    )
    memory_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    #: 归一化文本（全角→半角、小写、空白折叠），BM25 与去重都基于它
    normalized_content: Mapped[str] = mapped_column(Text, nullable=False)
    importance: Mapped[float] = mapped_column(Float, default=0.5)
    confidence: Mapped[float] = mapped_column(Float, default=0.8)
    #: user_explicit | agent_inferred | seed | import
    source_type: Mapped[str] = mapped_column(String(32), default="user_explicit")
    source_reference: Mapped[str | None] = mapped_column(String(512), default=None)
    consent_status: Mapped[str] = mapped_column(String(16), default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    occurred_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    embedding = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    extra: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB, default=dict)
    #: BM25 文档长度（token 数），随倒排索引一起维护
    doc_len: Mapped[int] = mapped_column(Integer, default=0)

    person: Mapped[Person | None] = relationship(back_populates="memories")

    __table_args__ = (
        Index("ix_memories_user_type_consent", "user_id", "memory_type", "consent_status"),
        Index("ix_memories_user_occurred", "user_id", "occurred_at"),
    )


class MemoryTerm(Base):
    """BM25 倒排索引。一条记忆的每个 distinct token 一行。"""

    __tablename__ = "memory_terms"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    memory_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("memories.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[str] = mapped_column(String(128), nullable=False)
    term: Mapped[str] = mapped_column(String(128), nullable=False)
    tf: Mapped[int] = mapped_column(Integer, default=1)

    __table_args__ = (
        Index("ix_memory_terms_user_term", "user_id", "term"),
        UniqueConstraint("memory_id", "term", name="uq_memory_term"),
    )


class PendingAction(Base):
    """Human-in-the-Loop 的一等公民。副作用只由 action_executor 在 confirmed 后执行。"""

    __tablename__ = "pending_actions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    session_id: Mapped[str | None] = mapped_column(String(128), index=True, default=None)
    #: create_reminder | confirm_memory | delete_memory | update_person | send_message
    action_type: Mapped[str] = mapped_column(String(48), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    status: Mapped[str] = mapped_column(String(16), default="proposed", index=True)
    hint: Mapped[str | None] = mapped_column(Text, default=None)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB, default=None)
    error: Mapped[str | None] = mapped_column(Text, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)


class Reminder(Base):
    __tablename__ = "reminders"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    person_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("persons.id", ondelete="SET NULL"), default=None
    )
    title: Mapped[str] = mapped_column(String(400), nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, default=None)
    due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    status: Mapped[str] = mapped_column(String(16), default="open", index=True)
    source_action_id: Mapped[str | None] = mapped_column(String(36), default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class TurnTraceRow(Base):
    __tablename__ = "turn_traces"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    trace_id: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    session_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    #: 只存假名，不存原始 user_id
    user_pseudonym: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
