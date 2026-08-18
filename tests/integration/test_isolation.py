"""用户隔离 —— 系统最重要的安全属性。

刻意让两个用户的数据**高度相似**（同名联系人、同样的句子），
这样如果隔离失效，测试一定会红，而不是碰巧查不到。
"""

from __future__ import annotations

import pytest

from app.memory.actions import ActionRepository, ReminderRepository
from app.memory.repository import MemoryRepository, PersonRepository
from app.memory.schemas import MemoryCreate, RetrievalDecision
from app.retrieval.bm25 import BM25Retriever, PostgresPostingsSource
from app.retrieval.filters import RetrievalFilters
from app.retrieval.pipeline import HybridRetrievalPipeline
from app.retrieval.vector import PgVectorRetriever

pytestmark = pytest.mark.integration

SHARED_TEXT = "Lina 上周说团队正在招聘 AI 工程师"


@pytest.fixture
async def both_users(db, user_a, user_b):
    repo = MemoryRepository(db)
    a = await repo.create(MemoryCreate(user_id=user_a, memory_type="event", content=SHARED_TEXT,
                                       person_name="Lina Tan", consent_status="confirmed"))
    b = await repo.create(MemoryCreate(user_id=user_b, memory_type="event", content=SHARED_TEXT,
                                       person_name="Lina Tan", consent_status="confirmed"))
    secret = await repo.create(MemoryCreate(
        user_id=user_b, memory_type="commitment", content="user-b 的私密承诺，绝不能泄漏",
        consent_status="confirmed"))
    await db.flush()
    return {"a": a, "b": b, "secret": secret}


class TestRepositoryIsolation:
    async def test_cannot_get_other_users_memory(self, db, user_a, both_users):
        assert await MemoryRepository(db).get(user_a, both_users["b"].id) is None

    async def test_list_returns_only_own(self, db, user_a, both_users):
        rows = await MemoryRepository(db).list(user_a, limit=100)
        assert all(m.user_id == user_a for m in rows)
        assert both_users["b"].id not in {m.id for m in rows}

    async def test_count_scoped(self, db, user_a, user_b, both_users):
        assert await MemoryRepository(db).count(user_a) == 1
        assert await MemoryRepository(db).count(user_b) == 2

    async def test_cannot_delete_other_users_memory(self, db, user_a, user_b, both_users):
        assert await MemoryRepository(db).delete(user_a, both_users["b"].id) is False
        assert await MemoryRepository(db).get(user_b, both_users["b"].id) is not None

    async def test_cannot_change_consent_of_other_users_memory(self, db, user_a, both_users):
        assert await MemoryRepository(db).set_consent(user_a, both_users["b"].id, "rejected") is None

    async def test_person_lookup_scoped(self, db, user_a, user_b, both_users):
        pa = await PersonRepository(db).find_by_name(user_a, "Lina Tan")
        pb = await PersonRepository(db).find_by_name(user_b, "Lina Tan")
        assert pa.id != pb.id

    async def test_cannot_attach_memory_to_other_users_person(self, db, user_a, user_b, both_users):
        pb = await PersonRepository(db).find_by_name(user_b, "Lina Tan")
        with pytest.raises(PermissionError):
            await MemoryRepository(db).create(MemoryCreate(
                user_id=user_a, memory_type="event", content="越权尝试", person_id=pb.id))


class TestRetrievalIsolation:
    async def test_bm25_scoped(self, db, user_a, both_users):
        hits = await BM25Retriever(PostgresPostingsSource(db)).search(
            "Lina 招聘", RetrievalFilters(user_id=user_a))
        assert {h.memory_id for h in hits} <= {both_users["a"].id}

    async def test_vector_scoped(self, db, user_a, both_users):
        hits = await PgVectorRetriever(db).search(
            "招聘 AI 工程师", RetrievalFilters(user_id=user_a))
        assert both_users["b"].id not in {h.memory_id for h in hits}

    async def test_pipeline_scoped(self, db, user_a, both_users):
        ctx = await HybridRetrievalPipeline(db).retrieve(
            RetrievalDecision(should_retrieve=True, rewritten_query="Lina 招聘 AI 工程师"), user_a)
        ids = {m.memory_id for m in ctx.memories}
        assert both_users["b"].id not in ids and both_users["secret"].id not in ids

    async def test_secret_never_leaks_by_semantic_similarity(self, db, user_a, both_users):
        ctx = await HybridRetrievalPipeline(db).retrieve(
            RetrievalDecision(should_retrieve=True, rewritten_query="私密承诺"), user_a)
        assert all("user-b" not in m.content for m in ctx.memories)

    async def test_filters_reject_empty_user_id(self):
        with pytest.raises(ValueError):
            RetrievalFilters(user_id="")


class TestActionAndReminderIsolation:
    async def test_action_scoped(self, db, user_a, user_b):
        repo = ActionRepository(db)
        act = await repo.propose(user_b, "create_reminder", {"title": "b 的提醒"})
        assert await repo.get(user_a, act.id) is None
        assert await repo.list(user_a) == []

    async def test_cannot_transition_other_users_action(self, db, user_a, user_b):
        repo = ActionRepository(db)
        act = await repo.propose(user_b, "create_reminder", {"title": "b 的提醒"})
        with pytest.raises(KeyError):
            await repo.transition(user_a, act.id, "confirmed")

    async def test_cannot_execute_other_users_action(self, db, user_a, user_b):
        from app.services.action_executor import ActionExecutor

        act = await ActionRepository(db).propose(user_b, "create_reminder", {"title": "x"})
        with pytest.raises(KeyError):
            await ActionExecutor(db).confirm_and_execute(user_a, act.id)

    async def test_reminder_scoped(self, db, user_a, user_b):
        repo = ReminderRepository(db)
        r = await repo.create(user_b, "b 的提醒")
        assert await repo.get(user_a, r.id) is None
        assert await repo.list(user_a) == []


class TestToolIsolation:
    async def test_search_tool_cannot_reach_other_user(self, db, user_a, both_users):
        from app.observability.metrics import TurnTrace
        from app.tools.deps import ToolDeps
        from app.tools.toolset import build_tools

        tools = {f.__name__: f for f in build_tools(
            ToolDeps(session=db, user_id=user_a, session_id="s", trace=TurnTrace("t", "s", "u")))}
        res = await tools["search_memory"](query="Lina 招聘 AI 工程师", top_k=20)
        ids = {m["memory_id"] for m in res["memories"]}
        assert both_users["b"].id not in ids and both_users["secret"].id not in ids

    async def test_confirm_tool_cannot_touch_other_user(self, db, user_a, both_users):
        from app.observability.metrics import TurnTrace
        from app.tools.deps import ToolDeps
        from app.tools.toolset import build_tools

        tools = {f.__name__: f for f in build_tools(
            ToolDeps(session=db, user_id=user_a, session_id="s", trace=TurnTrace("t", "s", "u")))}
        res = await tools["confirm_memory"](memory_id=both_users["b"].id)
        assert res["status"] == "error"
