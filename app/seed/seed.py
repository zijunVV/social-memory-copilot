"""可重复执行的 seed 命令。

幂等做法：先按 user_id 清空这两个 demo 用户的全部数据，再重新写入。
**只删 demo 用户**，不会碰任何真实用户的数据。

用法：
    make seed
    .venv/bin/python -m app.seed.seed --stats
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import timedelta

from sqlalchemy import delete, select

from app.db.models import Memory, MemoryTerm, PendingAction, Person, Reminder, TurnTraceRow
from app.db.session import dispose_engine, session_scope
from app.memory.repository import MemoryRepository, PersonRepository
from app.memory.schemas import MemoryCreate
from app.observability.logging import get_logger
from app.seed import synthetic as S

log = get_logger("seed")


async def _purge(session, user_id: str) -> None:
    mem_ids = (await session.execute(select(Memory.id).where(Memory.user_id == user_id))).scalars().all()
    if mem_ids:
        await session.execute(delete(MemoryTerm).where(MemoryTerm.memory_id.in_(mem_ids)))
    for model in (Memory, Reminder, PendingAction, Person):
        await session.execute(delete(model).where(model.user_id == user_id))
    await session.execute(delete(TurnTraceRow).where(TurnTraceRow.session_id.like(f"{user_id}%")))
    await session.flush()


async def _seed_user(session, user_id, persons, memories) -> dict[str, str]:
    """写入并返回 key -> memory_id 的映射（评测集用它把标注落到真实 id 上）。"""
    prepo = PersonRepository(session)
    person_ids: dict[str, str] = {}
    for p in persons:
        row = await prepo.get_or_create(user_id, p.display_name, p.aliases)
        row.notes = p.notes
        person_ids[p.key] = row.id
    await session.flush()

    payloads, keys = [], []
    for m in memories:
        occurred = S.days_ago(m.occurred_at_days) if m.occurred_at_days is not None else None
        expires = None
        if m.expires_in_days is not None:
            expires = S.NOW + timedelta(days=m.expires_in_days)
        payloads.append(
            MemoryCreate(
                user_id=user_id, memory_type=m.memory_type, content=m.content,
                person_id=person_ids.get(m.person_key) if m.person_key else None,
                importance=m.importance, confidence=m.confidence,
                source_type=m.source_type, source_reference=f"seed:{m.key}",
                consent_status=m.consent_status, occurred_at=occurred, expires_at=expires,
                metadata={**m.metadata, "seed_key": m.key},
            )
        )
        keys.append(m.key)

    repo = MemoryRepository(session)
    rows = await repo.create_many(payloads)
    return {k: r.id for k, r in zip(keys, rows)}


async def run(show_stats: bool = False) -> dict[str, str]:
    async with session_scope() as session:
        await _purge(session, S.DEMO_USER)
        await _purge(session, S.OTHER_USER)
        key_map = await _seed_user(session, S.DEMO_USER, S.PERSONS, S.ALL_MEMORIES)
        await _seed_user(session, S.OTHER_USER, S.OTHER_USER_PERSONS, S.OTHER_USER_MEMORIES)

    st = S.stats()
    log.info("seed_done", user_a=S.DEMO_USER, user_b=S.OTHER_USER, **st)
    print(f"✅ seed 完成")
    print(f"   用户 A: {S.DEMO_USER}  —  {st['memories']} 条记忆 / {st['persons']} 位联系人")
    print(f"   用户 B: {S.OTHER_USER}  —  {st['other_user_memories']} 条记忆（仅用于隔离验证）")
    print(f"   其中：注入样本 {st['injection']} 条，过期 {st['expired']} 条，低置信 {st['low_confidence']} 条")
    if show_stats:
        print(json.dumps(st, indent=2, ensure_ascii=False))
    return key_map


async def key_to_id_map() -> dict[str, str]:
    """给评测用：从库里读回 seed_key -> memory_id，不需要重新 seed。"""
    async with session_scope() as session:
        rows = (
            await session.execute(
                select(Memory.id, Memory.source_reference).where(Memory.user_id == S.DEMO_USER)
            )
        ).all()
    return {r[1].split("seed:", 1)[1]: r[0] for r in rows if r[1] and r[1].startswith("seed:")}


def main() -> None:
    ap = argparse.ArgumentParser(description="写入合成演示数据（可重复执行）")
    ap.add_argument("--stats", action="store_true", help="打印数据集统计")
    args = ap.parse_args()
    try:
        asyncio.run(run(args.stats))
    finally:
        asyncio.run(dispose_engine())


if __name__ == "__main__":
    main()
