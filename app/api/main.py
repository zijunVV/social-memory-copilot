"""FastAPI 应用：对话、记忆管理、HITL 确认、演示 UI。"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import current_user, get_db
from app.api.schemas import (
    ActionResponse, CreateSessionRequest, HealthResponse, MessageRequest,
    MessageResponse, ReadyResponse, SessionResponse,
)
from app.config import get_settings
from app.db.models import Memory, Person
from app.db.session import dispose_engine, get_engine
from app.memory.actions import ActionRepository, InvalidTransition, ReminderRepository
from app.memory.repository import MemoryRepository, PersonRepository, person_to_read, to_read
from app.observability.logging import configure_logging, get_logger
from app.services.action_executor import ActionExecutor, NotConfirmed
from app.services.orchestrator import Orchestrator

log = get_logger("api")
STATIC_DIR = Path(__file__).parent / "static"

_session_service = None


def get_adk_session_service():
    """ADK 的 DatabaseSessionService。

    注意：它**自己管理自己的表**（sessions / events / app_states / user_states /
    adk_internal_metadata），首次连接时自动建表，不在我们的 Alembic 迁移里。
    这是刻意的：ADK 的 session schema 属于框架，跟着框架版本走比我们手工维护更安全。
    """
    global _session_service
    if _session_service is None:
        from google.adk.sessions import DatabaseSessionService

        _session_service = DatabaseSessionService(db_url=get_settings().database_url)
    return _session_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    settings = get_settings()
    # 预热 embedding 模型：否则第一次请求会把模型加载时间算进检索延迟
    try:
        from app.models.embeddings import warmup_embedder

        e = warmup_embedder()
        log.info("startup", embedder=e.name, dim=e.dim, llm_provider=settings.llm_provider,
                 reranker=settings.reranker)
    except Exception as exc:  # pragma: no cover
        log.warning("warmup_failed", error=str(exc)[:200])
    yield
    await dispose_engine()


app = FastAPI(
    title="Social Memory Copilot",
    description="带长期记忆的数字人格与社交助手",
    version="0.1.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------- 健康检查

@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    """存活探针：不碰数据库，只证明进程活着。"""
    return HealthResponse(status="ok", app=get_settings().app_name)


@app.get("/ready", response_model=ReadyResponse, tags=["ops"])
async def ready() -> ReadyResponse:
    """就绪探针：数据库 + pgvector 扩展 + 迁移版本 + embedding provider。"""
    checks: dict[str, Any] = {}
    ok = True
    try:
        async with get_engine().connect() as conn:
            await conn.execute(text("SELECT 1"))
            checks["database"] = "ok"
            ext = (await conn.execute(
                text("SELECT count(*) FROM pg_extension WHERE extname='vector'")
            )).scalar_one()
            checks["pgvector"] = "ok" if ext else "missing"
            ok = ok and bool(ext)
            try:
                ver = (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar_one()
                checks["migration"] = ver
            except Exception:
                checks["migration"] = "not_migrated"
                ok = False
    except Exception as exc:
        checks["database"] = f"error: {type(exc).__name__}"
        ok = False

    s = get_settings()

    # ---- 配置诊断：只暴露"形状"，绝不暴露值 ----
    # 部署时最常见的两类错误是「连接串方言写错」和「密钥没配进来」，
    # 光看 OperationalError/ArgumentError 根本分不清。这里给出足够定位的信息，
    # 同时保证不泄露任何凭据：只报 scheme、主机名尾段、以及密钥是否存在。
    raw = s.database_url or ""
    scheme = raw.split("://", 1)[0] if "://" in raw else "(缺失)"
    checks["database_url_scheme"] = scheme
    checks["database_driver_ok"] = scheme.startswith("postgresql+")
    # 只报**类别**而不是真实主机名：定位问题需要的信息是「用的 pooler 还是直连」，
    # 不是具体连的哪台机器。报出完整主机名属于不必要的信息披露。
    host = ""
    if "@" in raw and "://" in raw:
        host = raw.rsplit("@", 1)[-1].split("/", 1)[0].split(":")[0]
    if not host:
        kind = "(未解析)"
    elif "pooler.supabase.com" in host:
        kind = "supabase_pooler"
    elif "supabase.co" in host:
        kind = "supabase_direct"  # 免费版仅 IPv6，serverless 连不上
    elif host in ("localhost", "127.0.0.1"):
        # 标签刻意不回显主机名本身：既避免信息披露，
        # 也让「响应里不得出现任何主机名」这条测试能严格成立
        kind = "local_or_unset"
    else:
        kind = "other"
    checks["database_host_kind"] = kind

    checks["llm_provider"] = s.llm_provider
    checks["llm_available"] = s.has_llm
    checks["llm_key_configured"] = bool(
        s.deepseek_api_key or s.openai_api_key or s.google_api_key
    )
    checks["admin_seed_enabled"] = bool(s.admin_token)
    checks["embedding_provider"] = s.embedding_provider
    checks["reranker"] = s.reranker
    return ReadyResponse(status="ready" if ok else "not_ready", checks=checks)


# --------------------------------------------------------------- 会话

@app.post("/sessions", response_model=SessionResponse, tags=["chat"], status_code=201)
async def create_session(
    body: CreateSessionRequest, user_id: str = Depends(current_user)
) -> SessionResponse:
    svc = get_adk_session_service()
    s = await svc.create_session(
        app_name=get_settings().app_name, user_id=user_id,
        session_id=body.session_id, state=body.initial_state or {},
    )
    return SessionResponse(session_id=s.id, user_id=user_id, state=dict(s.state or {}))


@app.get("/sessions/{session_id}", response_model=SessionResponse, tags=["chat"])
async def get_session(session_id: str, user_id: str = Depends(current_user)) -> SessionResponse:
    svc = get_adk_session_service()
    s = await svc.get_session(
        app_name=get_settings().app_name, user_id=user_id, session_id=session_id
    )
    if s is None:
        raise HTTPException(404, "会话不存在")
    return SessionResponse(
        session_id=s.id, user_id=user_id, state=dict(s.state or {}),
        event_count=len(s.events or []),
    )


@app.post("/sessions/{session_id}/messages", response_model=MessageResponse, tags=["chat"])
async def post_message(
    session_id: str,
    body: MessageRequest,
    user_id: str = Depends(current_user),
    db: AsyncSession = Depends(get_db),
) -> MessageResponse:
    svc = get_adk_session_service()
    app_name = get_settings().app_name
    sess = await svc.get_session(app_name=app_name, user_id=user_id, session_id=session_id)
    if sess is None:
        sess = await svc.create_session(app_name=app_name, user_id=user_id, session_id=session_id)

    orc = Orchestrator(db, adk_session_service=svc, app_name=app_name)
    result = await orc.handle_turn(
        user_id, sess.id, body.message, state=dict(sess.state or {})
    )
    await _persist_state(svc, app_name, user_id, sess.id, result.state)

    payload = result.to_dict()
    return MessageResponse(session_id=sess.id, **{k: payload[k] for k in (
        "reply", "mode", "trace", "retrieval", "memory_access",
        "citations", "pending_action", "state", "events"
    )})


async def _persist_state(svc, app_name: str, user_id: str, session_id: str, state: dict) -> None:
    """把短期记忆写回 ADK session。

    用 append_event + state_delta 是 ADK 的正规写法；这里用它把
    current_person / pending_action 等短期状态持久化，从而实现跨会话恢复。
    """
    if not state:
        return
    try:
        from google.adk.events import Event, EventActions

        await svc.append_event(
            session=await svc.get_session(app_name=app_name, user_id=user_id, session_id=session_id),
            event=Event(
                author="system",
                actions=EventActions(state_delta={k: v for k, v in state.items() if v is not None}),
            ),
        )
    except Exception as exc:  # 状态写回失败不该让整轮请求失败
        log.warning("state_persist_failed", error=str(exc)[:200])


# --------------------------------------------------------------- 记忆

@app.get("/memories", tags=["memory"])
async def list_memories(
    user_id: str = Depends(current_user),
    db: AsyncSession = Depends(get_db),
    consent_status: str | None = Query(default=None, pattern="^(pending|confirmed|rejected)$"),
    memory_type: str | None = None,
    person_id: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    repo = MemoryRepository(db)
    rows = await repo.list(
        user_id, consent_status=consent_status, memory_type=memory_type,
        person_id=person_id, limit=limit, offset=offset,
    )
    names = {p.id: p.display_name for p in await PersonRepository(db).list_all(user_id)}
    return {
        "count": len(rows),
        "total_confirmed": await repo.count(user_id, consent_status="confirmed"),
        "total_pending": await repo.count(user_id, consent_status="pending"),
        "memories": [to_read(m, names.get(m.person_id)).model_dump(mode="json") for m in rows],
    }


@app.get("/memories/{memory_id}", tags=["memory"])
async def get_memory(
    memory_id: str, user_id: str = Depends(current_user), db: AsyncSession = Depends(get_db)
) -> dict[str, Any]:
    mem = await MemoryRepository(db).get(user_id, memory_id)
    if mem is None:
        raise HTTPException(404, "记忆不存在")
    name = None
    if mem.person_id:
        p = await PersonRepository(db).get(user_id, mem.person_id)
        name = p.display_name if p else None
    return to_read(mem, name).model_dump(mode="json")


@app.post("/memories/{memory_id}/confirm", tags=["memory"])
async def confirm_memory(
    memory_id: str, user_id: str = Depends(current_user), db: AsyncSession = Depends(get_db)
) -> dict[str, Any]:
    mem = await MemoryRepository(db).set_consent(user_id, memory_id, "confirmed")
    if mem is None:
        raise HTTPException(404, "记忆不存在")
    return {"memory_id": mem.id, "consent_status": mem.consent_status}


@app.post("/memories/{memory_id}/reject", tags=["memory"])
async def reject_memory(
    memory_id: str, user_id: str = Depends(current_user), db: AsyncSession = Depends(get_db)
) -> dict[str, Any]:
    mem = await MemoryRepository(db).set_consent(user_id, memory_id, "rejected")
    if mem is None:
        raise HTTPException(404, "记忆不存在")
    return {"memory_id": mem.id, "consent_status": mem.consent_status}


@app.delete("/memories/{memory_id}", tags=["memory"], status_code=200)
async def delete_memory(
    memory_id: str, user_id: str = Depends(current_user), db: AsyncSession = Depends(get_db)
) -> dict[str, Any]:
    ok = await MemoryRepository(db).delete(user_id, memory_id)
    if not ok:
        raise HTTPException(404, "记忆不存在")
    return {"memory_id": memory_id, "deleted": True}


@app.get("/persons", tags=["memory"])
async def list_persons(
    user_id: str = Depends(current_user), db: AsyncSession = Depends(get_db)
) -> dict[str, Any]:
    rows = await PersonRepository(db).list_all(user_id)
    return {"count": len(rows), "persons": [person_to_read(p).model_dump() for p in rows]}


# --------------------------------------------------------------- 提醒 / 动作

@app.get("/reminders", tags=["hitl"])
async def list_reminders(
    user_id: str = Depends(current_user),
    db: AsyncSession = Depends(get_db),
    status: str = Query(default="open", pattern="^(open|done|all)$"),
) -> dict[str, Any]:
    rows = await ReminderRepository(db).list(user_id, status=None if status == "all" else status)
    return {
        "count": len(rows),
        "reminders": [
            {
                "id": r.id, "title": r.title, "notes": r.notes, "status": r.status,
                "due_at": r.due_at.isoformat() if r.due_at else None,
                "person_id": r.person_id, "source_action_id": r.source_action_id,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
    }


@app.get("/actions", tags=["hitl"])
async def list_actions(
    user_id: str = Depends(current_user),
    db: AsyncSession = Depends(get_db),
    status: str | None = None,
) -> dict[str, Any]:
    rows = await ActionRepository(db).list(user_id, status=status)
    return {
        "count": len(rows),
        "actions": [
            {
                "id": a.id, "action_type": a.action_type, "status": a.status,
                "payload": a.payload, "hint": a.hint, "result": a.result, "error": a.error,
                "created_at": a.created_at.isoformat(),
            }
            for a in rows
        ],
    }


@app.post("/actions/{action_id}/confirm", response_model=ActionResponse, tags=["hitl"])
async def confirm_action(
    action_id: str, user_id: str = Depends(current_user), db: AsyncSession = Depends(get_db)
) -> ActionResponse:
    """用户确认 → 这是副作用**唯一**的合法触发点。"""
    try:
        action = await ActionExecutor(db).confirm_and_execute(user_id, action_id)
    except KeyError:
        raise HTTPException(404, "动作不存在")
    except InvalidTransition as exc:
        raise HTTPException(409, str(exc))
    except NotConfirmed as exc:
        raise HTTPException(409, str(exc))
    return ActionResponse(
        action_id=action.id, status=action.status, action_type=action.action_type,
        result=action.result, error=action.error,
    )


@app.post("/actions/{action_id}/reject", response_model=ActionResponse, tags=["hitl"])
async def reject_action(
    action_id: str, user_id: str = Depends(current_user), db: AsyncSession = Depends(get_db)
) -> ActionResponse:
    try:
        action = await ActionExecutor(db).reject(user_id, action_id)
    except KeyError:
        raise HTTPException(404, "动作不存在")
    except InvalidTransition as exc:
        raise HTTPException(409, str(exc))
    return ActionResponse(
        action_id=action.id, status=action.status, action_type=action.action_type,
        result=action.result, error=action.error,
    )


# --------------------------------------------------------------- 运维：一次性灌种子

@app.post("/admin/seed", tags=["ops"], include_in_schema=False)
async def admin_seed(x_admin_token: str | None = Header(default=None)) -> dict[str, Any]:
    """给新部署灌入演示数据。**默认关闭**。

    为什么需要它：serverless 上没有"启动脚本"可以跑 seed，而在本地生成 SQL 再灌
    有个隐蔽的坑 —— 向量必须用**与线上完全相同**的 embedding 配置计算，
    配置一旦不一致，写进去的向量和查询时算出的向量不在同一空间，
    检索会**静默失效**（不报错，只是结果全错）。让线上应用自己算向量，从根上避免。

    安全约束：
    - `ADMIN_TOKEN` 未设置时返回 404，端点等于不存在
    - 令牌用 `secrets.compare_digest` 比对，避免计时侧信道
    - 只写 `demo-user-a` / `demo-user-b` 两个演示用户，碰不到真实用户数据
    """
    import secrets

    settings = get_settings()
    if not settings.admin_token:
        raise HTTPException(404, "Not Found")
    if not x_admin_token or not secrets.compare_digest(x_admin_token, settings.admin_token):
        raise HTTPException(403, "令牌无效")

    from app.seed.seed import run as seed_run

    await seed_run()
    from app.seed.synthetic import DEMO_USER, OTHER_USER

    async with get_engine().connect() as conn:
        counts = {}
        for uid in (DEMO_USER, OTHER_USER):
            counts[uid] = (await conn.execute(
                text("SELECT count(*) FROM memories WHERE user_id = :u"), {"u": uid}
            )).scalar_one()
    log.info("admin_seed_done", counts=counts)
    return {"status": "ok", "memory_counts": counts,
            "embedding_provider": settings.embedding_provider,
            "tokenizer": settings.tokenizer}


# --------------------------------------------------------------- UI

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index():
    f = STATIC_DIR / "index.html"
    if f.exists():
        return FileResponse(str(f))
    return JSONResponse({"message": "Social Memory Copilot API", "docs": "/docs"})
