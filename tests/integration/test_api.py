"""API 端点：健康检查、会话、记忆管理、HITL 确认、隔离。"""

from __future__ import annotations

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

pytestmark = pytest.mark.integration

UA = {"X-User-Id": "api-user-a"}
UB = {"X-User-Id": "api-user-b"}


@pytest_asyncio.fixture
async def client(db, test_db_url, monkeypatch):
    import app.api.main as main

    main._session_service = None
    transport = ASGITransport(app=main.app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    main._session_service = None


class TestOps:
    async def test_health(self, client):
        r = await client.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"

    async def test_health_needs_no_auth(self, client):
        assert (await client.get("/health")).status_code == 200

    async def test_ready_reports_checks(self, client):
        r = await client.get("/ready")
        body = r.json()
        assert r.status_code == 200
        assert body["checks"]["database"] == "ok"
        assert body["checks"]["pgvector"] == "ok"
        assert body["checks"]["migration"] != "not_migrated"

    async def test_ready_never_leaks_credentials(self, client):
        """/ready 会报配置诊断，但绝不能泄露凭据或主机名。

        驱动名（postgresql+psycopg）是诊断必需且非敏感；
        密码、用户名、完整主机名都不得出现。
        """
        from app.config import get_settings

        body = (await client.get("/ready")).text
        raw = get_settings().database_url
        if "@" in raw and "://" in raw:
            creds = raw.split("://", 1)[1].split("@", 1)[0]
            user, _, password = creds.partition(":")
            assert user not in body
            if password:
                assert password not in body
            host = raw.rsplit("@", 1)[-1].split("/", 1)[0].split(":")[0]
            assert host not in body
        assert raw not in body

    async def test_ready_reports_host_kind_not_hostname(self, client):
        checks = (await client.get("/ready")).json()["checks"]
        assert "database_host" not in checks
        assert checks["database_host_kind"]


class TestAuthGuard:
    async def test_missing_user_header_rejected(self, client):
        assert (await client.get("/memories")).status_code == 401

    async def test_blank_user_header_rejected(self, client):
        assert (await client.get("/memories", headers={"X-User-Id": "  "})).status_code == 401

    async def test_oversized_user_header_rejected(self, client):
        r = await client.get("/memories", headers={"X-User-Id": "x" * 200})
        assert r.status_code == 400


class TestSessions:
    async def test_create_and_get(self, client):
        r = await client.post("/sessions", json={}, headers=UA)
        assert r.status_code == 201
        sid = r.json()["session_id"]
        g = await client.get(f"/sessions/{sid}", headers=UA)
        assert g.status_code == 200 and g.json()["session_id"] == sid

    async def test_missing_session_404(self, client):
        assert (await client.get("/sessions/nope", headers=UA)).status_code == 404

    async def test_other_user_cannot_read_session(self, client):
        sid = (await client.post("/sessions", json={}, headers=UA)).json()["session_id"]
        assert (await client.get(f"/sessions/{sid}", headers=UB)).status_code == 404


class TestConversation:
    async def test_greeting_does_not_trigger_retrieval(self, client):
        sid = (await client.post("/sessions", json={}, headers=UA)).json()["session_id"]
        r = await client.post(f"/sessions/{sid}/messages", json={"message": "你好"}, headers=UA)
        body = r.json()
        assert r.status_code == 200
        assert body["retrieval"]["should_retrieve"] is False
        assert body["citations"] == []

    async def test_turn_returns_trace(self, client):
        sid = (await client.post("/sessions", json={}, headers=UA)).json()["session_id"]
        body = (await client.post(f"/sessions/{sid}/messages",
                                  json={"message": "你好"}, headers=UA)).json()
        assert body["trace"]["trace_id"] and "total_ms" in body["trace"]["latencies_ms"]

    async def test_trace_contains_no_raw_user_id(self, client):
        sid = (await client.post("/sessions", json={}, headers=UA)).json()["session_id"]
        body = (await client.post(f"/sessions/{sid}/messages",
                                  json={"message": "你好"}, headers=UA)).json()
        assert "api-user-a" not in str(body["trace"])

    async def test_empty_message_rejected(self, client):
        sid = (await client.post("/sessions", json={}, headers=UA)).json()["session_id"]
        r = await client.post(f"/sessions/{sid}/messages", json={"message": ""}, headers=UA)
        assert r.status_code == 422


class TestMemoryEndpoints:
    async def test_list_empty(self, client):
        assert (await client.get("/memories", headers=UA)).json()["count"] == 0

    async def test_full_lifecycle(self, client):
        sid = (await client.post("/sessions", json={}, headers=UA)).json()["session_id"]
        await client.post(f"/sessions/{sid}/messages",
                          json={"message": "请记住 Lina 喜欢直接沟通"}, headers=UA)
        listing = (await client.get("/memories?consent_status=pending", headers=UA)).json()
        assert listing["count"] >= 1
        mid = listing["memories"][0]["id"]

        assert (await client.get(f"/memories/{mid}", headers=UA)).status_code == 200
        c = await client.post(f"/memories/{mid}/confirm", headers=UA)
        assert c.json()["consent_status"] == "confirmed"
        d = await client.delete(f"/memories/{mid}", headers=UA)
        assert d.json()["deleted"] is True
        assert (await client.get(f"/memories/{mid}", headers=UA)).status_code == 404

    async def test_reject_endpoint(self, client):
        sid = (await client.post("/sessions", json={}, headers=UA)).json()["session_id"]
        await client.post(f"/sessions/{sid}/messages",
                          json={"message": "请记住 Marcus 喜欢看数据"}, headers=UA)
        mid = (await client.get("/memories?consent_status=pending",
                                headers=UA)).json()["memories"][0]["id"]
        assert (await client.post(f"/memories/{mid}/reject",
                                  headers=UA)).json()["consent_status"] == "rejected"

    async def test_cross_user_memory_access_404(self, client):
        sid = (await client.post("/sessions", json={}, headers=UA)).json()["session_id"]
        await client.post(f"/sessions/{sid}/messages",
                          json={"message": "请记住 Lina 喜欢直接沟通"}, headers=UA)
        mid = (await client.get("/memories", headers=UA)).json()["memories"][0]["id"]
        assert (await client.get(f"/memories/{mid}", headers=UB)).status_code == 404
        assert (await client.delete(f"/memories/{mid}", headers=UB)).status_code == 404


class TestHitlEndpoints:
    async def test_reminder_requires_confirmation(self, client):
        sid = (await client.post("/sessions", json={}, headers=UA)).json()["session_id"]
        body = (await client.post(f"/sessions/{sid}/messages",
                                  json={"message": "提醒我明天跟进 Lina"}, headers=UA)).json()
        assert body["pending_action"]["action_type"] == "create_reminder"
        assert (await client.get("/reminders", headers=UA)).json()["count"] == 0

        aid = body["pending_action"]["action_id"]
        conf = (await client.post(f"/actions/{aid}/confirm", headers=UA)).json()
        assert conf["status"] == "executed"
        assert (await client.get("/reminders", headers=UA)).json()["count"] == 1

    async def test_reconfirm_is_conflict(self, client):
        sid = (await client.post("/sessions", json={}, headers=UA)).json()["session_id"]
        body = (await client.post(f"/sessions/{sid}/messages",
                                  json={"message": "提醒我明天交周报"}, headers=UA)).json()
        aid = body["pending_action"]["action_id"]
        await client.post(f"/actions/{aid}/confirm", headers=UA)
        assert (await client.post(f"/actions/{aid}/confirm", headers=UA)).status_code == 409

    async def test_reject_prevents_creation(self, client):
        sid = (await client.post("/sessions", json={}, headers=UA)).json()["session_id"]
        body = (await client.post(f"/sessions/{sid}/messages",
                                  json={"message": "提醒我下周联系 Marcus"}, headers=UA)).json()
        aid = body["pending_action"]["action_id"]
        assert (await client.post(f"/actions/{aid}/reject", headers=UA)).json()["status"] == "rejected"
        assert (await client.get("/reminders", headers=UA)).json()["count"] == 0

    async def test_other_user_cannot_confirm(self, client):
        sid = (await client.post("/sessions", json={}, headers=UA)).json()["session_id"]
        body = (await client.post(f"/sessions/{sid}/messages",
                                  json={"message": "提醒我明天交周报"}, headers=UA)).json()
        aid = body["pending_action"]["action_id"]
        assert (await client.post(f"/actions/{aid}/confirm", headers=UB)).status_code == 404

    async def test_unknown_action_404(self, client):
        assert (await client.post("/actions/nope/confirm", headers=UA)).status_code == 404
