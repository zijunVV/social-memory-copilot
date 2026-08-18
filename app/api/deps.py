"""FastAPI 依赖。

鉴权用 `X-User-Id` 头代替 —— 这是一个**刻意的 MVP 简化**，README 里明说了。
但要注意：被简化掉的只是"如何证明你是谁"，**不是"你能看到什么"**。
拿到 user_id 之后的隔离逻辑是真实的、贯穿每一条 SQL 的，并且有测试覆盖。
接真实鉴权时，只需要把这个函数换成解 JWT，下游一行都不用改。
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import Depends, Header, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_sessionmaker


async def get_db() -> AsyncIterator[AsyncSession]:
    async with get_sessionmaker()() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def current_user(x_user_id: str | None = Header(default=None)) -> str:
    if not x_user_id or not x_user_id.strip():
        raise HTTPException(status_code=401, detail="缺少 X-User-Id 头")
    if len(x_user_id) > 128:
        raise HTTPException(status_code=400, detail="X-User-Id 过长")
    return x_user_id.strip()
