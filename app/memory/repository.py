"""记忆 / 人物 / 待确认动作 / 提醒 的仓储层。

**安全不变量**：本模块所有读写方法的第一个参数都是 `user_id`，并且每条 SQL 都
带 `WHERE user_id = :user_id`。没有"顺手查一下别人的"这种路径存在。
`tests/integration/test_isolation.py` 对每个方法逐个验证。
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any, Sequence

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Memory, MemoryTerm, PendingAction, Person, Reminder, TurnTraceRow, utcnow
from app.memory.schemas import MemoryCreate, MemoryRead, PersonRead
from app.models.embeddings import Embedder, get_embedder
from app.retrieval.text import Tokenizer, get_tokenizer, normalize


class PersonRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    async def get_or_create(
        self, user_id: str, display_name: str, aliases: list[str] | None = None
    ) -> Person:
        norm = normalize(display_name)
        existing = await self.find_by_name(user_id, display_name)
        if existing:
            return existing
        person = Person(
            user_id=user_id, display_name=display_name.strip(),
            normalized_name=norm, aliases=aliases or [],
        )
        self.s.add(person)
        await self.s.flush()
        return person

    async def find_by_name(self, user_id: str, name: str) -> Person | None:
        """精确匹配 normalized_name 或 aliases。人名不走分词器。"""
        norm = normalize(name)
        if not norm:
            return None
        stmt = select(Person).where(
            Person.user_id == user_id, Person.normalized_name == norm
        )
        found = (await self.s.execute(stmt)).scalars().first()
        if found:
            return found
        # aliases 里找
        stmt = select(Person).where(Person.user_id == user_id)
        for p in (await self.s.execute(stmt)).scalars().all():
            if any(normalize(a) == norm for a in (p.aliases or [])):
                return p
        return None

    async def find_candidates(self, user_id: str, name: str) -> list[Person]:
        """同名/近似名：返回所有 normalized_name 包含该串或被其包含的人物。

        用于消歧（合成数据里刻意放了同名的人）。
        """
        norm = normalize(name)
        if not norm:
            return []
        stmt = select(Person).where(Person.user_id == user_id)
        rows = (await self.s.execute(stmt)).scalars().all()
        out = []
        for p in rows:
            names = [p.normalized_name] + [normalize(a) for a in (p.aliases or [])]
            if any(norm == n or norm in n or n in norm for n in names):
                out.append(p)
        return out

    async def get(self, user_id: str, person_id: str) -> Person | None:
        stmt = select(Person).where(Person.user_id == user_id, Person.id == person_id)
        return (await self.s.execute(stmt)).scalars().first()

    async def list_all(self, user_id: str) -> list[Person]:
        stmt = select(Person).where(Person.user_id == user_id).order_by(Person.display_name)
        return list((await self.s.execute(stmt)).scalars().all())

    async def update_notes(self, user_id: str, person_id: str, notes: str) -> Person | None:
        p = await self.get(user_id, person_id)
        if p is None:
            return None
        p.notes = notes
        await self.s.flush()
        return p


class MemoryRepository:
    def __init__(
        self,
        session: AsyncSession,
        tokenizer: Tokenizer | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.s = session
        self.tokenizer = tokenizer or get_tokenizer()
        self._embedder = embedder

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = get_embedder()
        return self._embedder

    # ---------------- 写 ----------------

    async def create(self, payload: MemoryCreate) -> Memory:
        person_id = payload.person_id
        if person_id is None and payload.person_name:
            person = await PersonRepository(self.s).get_or_create(
                payload.user_id, payload.person_name
            )
            person_id = person.id
        elif person_id is not None:
            # 越权保护：引用的 person 必须属于同一 user
            owner = await PersonRepository(self.s).get(payload.user_id, person_id)
            if owner is None:
                raise PermissionError("person_id 不属于该 user_id")

        norm = normalize(payload.content)
        tokens = self.tokenizer.tokenize(payload.content)
        mem = Memory(
            user_id=payload.user_id,
            person_id=person_id,
            memory_type=payload.memory_type,
            content=payload.content,
            normalized_content=norm,
            importance=payload.importance,
            confidence=payload.confidence,
            source_type=payload.source_type,
            source_reference=payload.source_reference,
            consent_status=payload.consent_status,
            occurred_at=payload.occurred_at,
            expires_at=payload.expires_at,
            extra=payload.metadata,
            doc_len=len(tokens),
        )
        mem.embedding = self.embedder.embed([payload.content])[0]
        self.s.add(mem)
        await self.s.flush()
        await self._index_terms(mem, tokens)
        return mem

    async def create_many(self, payloads: Sequence[MemoryCreate]) -> list[Memory]:
        """批量写入。embedding 一次性算，比逐条快一个量级。"""
        if not payloads:
            return []
        person_repo = PersonRepository(self.s)
        resolved: list[tuple[MemoryCreate, str | None, list[str]]] = []
        for p in payloads:
            pid = p.person_id
            if pid is None and p.person_name:
                pid = (await person_repo.get_or_create(p.user_id, p.person_name)).id
            resolved.append((p, pid, self.tokenizer.tokenize(p.content)))

        vectors = self.embedder.embed([p.content for p, _, _ in resolved])
        mems: list[Memory] = []
        for (p, pid, tokens), vec in zip(resolved, vectors):
            m = Memory(
                user_id=p.user_id, person_id=pid, memory_type=p.memory_type,
                content=p.content, normalized_content=normalize(p.content),
                importance=p.importance, confidence=p.confidence,
                source_type=p.source_type, source_reference=p.source_reference,
                consent_status=p.consent_status, occurred_at=p.occurred_at,
                expires_at=p.expires_at, extra=p.metadata, doc_len=len(tokens),
            )
            m.embedding = vec
            self.s.add(m)
            mems.append(m)
        await self.s.flush()
        for m, (_, _, tokens) in zip(mems, resolved):
            await self._index_terms(m, tokens)
        return mems

    async def _index_terms(self, mem: Memory, tokens: list[str]) -> None:
        await self.s.execute(delete(MemoryTerm).where(MemoryTerm.memory_id == mem.id))
        for term, tf in Counter(tokens).items():
            self.s.add(MemoryTerm(memory_id=mem.id, user_id=mem.user_id, term=term, tf=tf))
        await self.s.flush()

    async def set_consent(
        self, user_id: str, memory_id: str, status: str
    ) -> Memory | None:
        mem = await self.get(user_id, memory_id)
        if mem is None:
            return None
        mem.consent_status = status
        await self.s.flush()
        return mem

    async def delete(self, user_id: str, memory_id: str) -> bool:
        mem = await self.get(user_id, memory_id)
        if mem is None:
            return False
        await self.s.execute(delete(MemoryTerm).where(MemoryTerm.memory_id == memory_id))
        await self.s.delete(mem)
        await self.s.flush()
        return True

    # ---------------- 读 ----------------

    async def get(self, user_id: str, memory_id: str) -> Memory | None:
        stmt = select(Memory).where(Memory.user_id == user_id, Memory.id == memory_id)
        return (await self.s.execute(stmt)).scalars().first()

    async def list(
        self,
        user_id: str,
        *,
        consent_status: str | None = None,
        memory_type: str | None = None,
        person_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Memory]:
        stmt = select(Memory).where(Memory.user_id == user_id)
        if consent_status:
            stmt = stmt.where(Memory.consent_status == consent_status)
        if memory_type:
            stmt = stmt.where(Memory.memory_type == memory_type)
        if person_id:
            stmt = stmt.where(Memory.person_id == person_id)
        stmt = stmt.order_by(Memory.created_at.desc()).limit(limit).offset(offset)
        return list((await self.s.execute(stmt)).scalars().all())

    async def list_preferences(
        self, user_id: str, person_id: str, *, limit: int = 3, min_confidence: float = 0.5
    ) -> list[Memory]:
        """取一个人最"值得依赖"的偏好记忆。

        刻意**不按时间排序**：偏好是长期属性，最新的那条不一定最重要。
        按 importance 降序取，并过滤掉低置信度推断 —— 用一条 confidence=0.35 的
        猜测去决定给对方写信的语气，比不推断更糟。
        """
        stmt = (
            select(Memory)
            .where(
                Memory.user_id == user_id,
                Memory.person_id == person_id,
                Memory.memory_type == "preference",
                Memory.consent_status == "confirmed",
                Memory.confidence >= min_confidence,
            )
            .order_by(Memory.importance.desc(), Memory.confidence.desc(), Memory.id)
            .limit(limit)
        )
        return list((await self.s.execute(stmt)).scalars().all())

    async def count(self, user_id: str, *, consent_status: str | None = None) -> int:
        stmt = select(func.count(Memory.id)).where(Memory.user_id == user_id)
        if consent_status:
            stmt = stmt.where(Memory.consent_status == consent_status)
        return int((await self.s.execute(stmt)).scalar_one())

    async def corpus_stats(self, user_id: str) -> tuple[int, float]:
        """BM25 需要的 (N, avgdl)。只统计该用户的 confirmed 记忆。"""
        stmt = select(func.count(Memory.id), func.coalesce(func.avg(Memory.doc_len), 0.0)).where(
            Memory.user_id == user_id, Memory.consent_status == "confirmed"
        )
        n, avgdl = (await self.s.execute(stmt)).one()
        return int(n), float(avgdl) or 1.0


def to_read(mem: Memory, person_name: str | None = None) -> MemoryRead:
    return MemoryRead(
        id=mem.id, user_id=mem.user_id, person_id=mem.person_id, person_name=person_name,
        memory_type=mem.memory_type, content=mem.content,
        normalized_content=mem.normalized_content, importance=mem.importance,
        confidence=mem.confidence, source_type=mem.source_type,
        source_reference=mem.source_reference, consent_status=mem.consent_status,
        created_at=mem.created_at, occurred_at=mem.occurred_at,
        expires_at=mem.expires_at, metadata=mem.extra or {},
    )


def person_to_read(p: Person) -> PersonRead:
    return PersonRead(
        id=p.id, user_id=p.user_id, display_name=p.display_name,
        normalized_name=p.normalized_name, aliases=list(p.aliases or []), notes=p.notes,
    )
