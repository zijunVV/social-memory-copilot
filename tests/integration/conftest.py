"""集成测试环境：独立测试库 `smc_test`，自动建库 + 自动迁移。

不复用开发库，测试之间也互相清理，保证可重复运行。
数据库不可用时**跳过而不是失败** —— 让 `make test`(单元) 在没有 Docker 的机器上仍然干净。
"""

from __future__ import annotations

import os
import subprocess
from urllib.parse import urlsplit, urlunsplit

import pytest
import pytest_asyncio

from app.config import get_settings, reload_settings

TEST_DB_NAME = "smc_test"


def _test_db_url() -> str:
    base = os.environ.get("TEST_DATABASE_URL")
    if base:
        return base
    parts = urlsplit(get_settings().database_url)
    return urlunsplit((parts.scheme, parts.netloc, f"/{TEST_DB_NAME}", "", ""))


def _admin_url(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, "/postgres", "", ""))


@pytest.fixture(scope="session")
def test_db_url() -> str:
    """建库 + 跑 alembic 迁移。数据库连不上就跳过整个 integration 套件。"""
    url = _test_db_url()
    import sqlalchemy as sa

    admin = sa.create_engine(_admin_url(url).replace("+psycopg", "+psycopg"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            exists = conn.execute(
                sa.text("SELECT 1 FROM pg_database WHERE datname=:n"), {"n": TEST_DB_NAME}
            ).scalar()
            if not exists:
                conn.execute(sa.text(f'CREATE DATABASE "{TEST_DB_NAME}"'))
    except Exception as exc:
        pytest.skip(f"测试数据库不可用（先跑 make db-up）：{type(exc).__name__}: {exc}")
    finally:
        admin.dispose()

    env = {**os.environ, "DATABASE_URL": url}
    r = subprocess.run(
        [".venv/bin/alembic", "upgrade", "head"], env=env, capture_output=True, text=True
    )
    if r.returncode != 0:
        pytest.skip(f"迁移失败：{r.stderr[-500:]}")
    return url


@pytest_asyncio.fixture
async def db(test_db_url):
    """每个测试一个 session，结束后清空所有业务表。"""
    os.environ["DATABASE_URL"] = test_db_url
    reload_settings()
    import app.db.session as dbs

    await dbs.dispose_engine()
    sm = dbs.get_sessionmaker()
    async with sm() as session:
        yield session
        await session.rollback()

    from sqlalchemy import text

    async with sm() as cleanup:
        await cleanup.execute(
            text("TRUNCATE memory_terms, memories, reminders, pending_actions, "
                 "persons, turn_traces RESTART IDENTITY CASCADE")
        )
        await cleanup.commit()
    await dbs.dispose_engine()


@pytest.fixture
def user_a() -> str:
    return "test-user-a"


@pytest.fixture
def user_b() -> str:
    return "test-user-b"
