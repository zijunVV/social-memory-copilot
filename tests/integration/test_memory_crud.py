"""记忆 CRUD、倒排索引维护、consent 状态流转。"""

from __future__ import annotations

import pytest

from app.db.models import MemoryTerm
from app.memory.repository import MemoryRepository, PersonRepository
from app.memory.schemas import MemoryCreate

pytestmark = pytest.mark.integration


def payload(user_id, content="Lina 喜欢直接沟通", **kw):
    return MemoryCreate(user_id=user_id, memory_type=kw.pop("memory_type", "preference"),
                        content=content, **kw)


class TestCreate:
    async def test_creates_with_normalized_content(self, db, user_a):
        m = await MemoryRepository(db).create(payload(user_a, "Ｌｉｎａ 喜欢  直接沟通"))
        assert m.normalized_content == "lina 喜欢 直接沟通"

    async def test_computes_embedding(self, db, user_a):
        m = await MemoryRepository(db).create(payload(user_a))
        assert m.embedding is not None and len(m.embedding) > 0

    async def test_builds_inverted_index(self, db, user_a):
        from sqlalchemy import select

        m = await MemoryRepository(db).create(payload(user_a))
        terms = (await db.execute(
            select(MemoryTerm).where(MemoryTerm.memory_id == m.id)
        )).scalars().all()
        assert terms and m.doc_len == sum(t.tf for t in terms)

    async def test_auto_creates_person(self, db, user_a):
        m = await MemoryRepository(db).create(payload(user_a, person_name="Lina Tan"))
        assert m.person_id
        assert (await PersonRepository(db).get(user_a, m.person_id)).display_name == "Lina Tan"

    async def test_reuses_existing_person(self, db, user_a):
        repo = MemoryRepository(db)
        a = await repo.create(payload(user_a, "a", person_name="Lina Tan"))
        b = await repo.create(payload(user_a, "b", person_name="lina tan"))
        assert a.person_id == b.person_id

    async def test_default_consent_is_pending(self, db, user_a):
        assert (await MemoryRepository(db).create(payload(user_a))).consent_status == "pending"

    async def test_batch_create(self, db, user_a):
        rows = await MemoryRepository(db).create_many(
            [payload(user_a, f"记忆 {i}") for i in range(5)]
        )
        assert len(rows) == 5 and all(r.embedding is not None for r in rows)


class TestRead:
    async def test_get_by_id(self, db, user_a):
        m = await MemoryRepository(db).create(payload(user_a))
        assert (await MemoryRepository(db).get(user_a, m.id)).id == m.id

    async def test_get_missing_returns_none(self, db, user_a):
        assert await MemoryRepository(db).get(user_a, "no-such-id") is None

    async def test_filter_by_consent_and_type(self, db, user_a):
        repo = MemoryRepository(db)
        await repo.create(payload(user_a, "a", consent_status="confirmed"))
        await repo.create(payload(user_a, "b", memory_type="event"))
        assert len(await repo.list(user_a, consent_status="confirmed")) == 1
        assert len(await repo.list(user_a, memory_type="event")) == 1

    async def test_corpus_stats_counts_only_confirmed(self, db, user_a):
        repo = MemoryRepository(db)
        await repo.create(payload(user_a, "confirmed one", consent_status="confirmed"))
        await repo.create(payload(user_a, "pending one"))
        n, avgdl = await repo.corpus_stats(user_a)
        assert n == 1 and avgdl > 0

    async def test_list_preferences_orders_by_importance_not_recency(self, db, user_a):
        """给对方写信的语气必须来自最重要的偏好，而不是最新写入的那条。"""
        repo = MemoryRepository(db)
        p = await PersonRepository(db).get_or_create(user_a, "Lina Tan")
        await repo.create(payload(user_a, "低重要度偏好", person_id=p.id,
                                  importance=0.1, consent_status="confirmed"))
        await repo.create(payload(user_a, "高重要度偏好", person_id=p.id,
                                  importance=0.9, consent_status="confirmed"))
        rows = await repo.list_preferences(user_a, p.id)
        assert rows[0].content == "高重要度偏好"

    async def test_list_preferences_drops_low_confidence(self, db, user_a):
        repo = MemoryRepository(db)
        p = await PersonRepository(db).get_or_create(user_a, "Lina Tan")
        await repo.create(payload(user_a, "不确定的猜测", person_id=p.id,
                                  confidence=0.3, consent_status="confirmed"))
        assert await repo.list_preferences(user_a, p.id) == []


class TestConsentTransitions:
    async def test_pending_to_confirmed(self, db, user_a):
        repo = MemoryRepository(db)
        m = await repo.create(payload(user_a))
        assert (await repo.set_consent(user_a, m.id, "confirmed")).consent_status == "confirmed"

    async def test_pending_to_rejected(self, db, user_a):
        repo = MemoryRepository(db)
        m = await repo.create(payload(user_a))
        assert (await repo.set_consent(user_a, m.id, "rejected")).consent_status == "rejected"

    async def test_rejected_memory_excluded_from_retrieval(self, db, user_a):
        from app.retrieval.bm25 import BM25Retriever, PostgresPostingsSource
        from app.retrieval.filters import RetrievalFilters

        repo = MemoryRepository(db)
        m = await repo.create(payload(user_a, "特殊关键词 zzztest", consent_status="confirmed"))
        r = BM25Retriever(PostgresPostingsSource(db))
        assert await r.search("zzztest", RetrievalFilters(user_id=user_a))
        await repo.set_consent(user_a, m.id, "rejected")
        assert await r.search("zzztest", RetrievalFilters(user_id=user_a)) == []


class TestDelete:
    async def test_delete_removes_memory_and_terms(self, db, user_a):
        from sqlalchemy import func, select

        repo = MemoryRepository(db)
        m = await repo.create(payload(user_a))
        assert await repo.delete(user_a, m.id) is True
        assert await repo.get(user_a, m.id) is None
        left = (await db.execute(
            select(func.count(MemoryTerm.id)).where(MemoryTerm.memory_id == m.id)
        )).scalar_one()
        assert left == 0

    async def test_delete_missing_returns_false(self, db, user_a):
        assert await MemoryRepository(db).delete(user_a, "nope") is False
