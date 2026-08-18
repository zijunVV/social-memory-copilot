"""结构化日志 + trace_id。

红线：日志里不得出现 API Key、完整数据库连接串、完整隐私内容、完整 Prompt。
`scrub()` 做最后一道兜底过滤，`pseudonymize_user()` 保证 user_id 只以假名出现。
"""

from __future__ import annotations

import hashlib
import logging
import re
import sys
import uuid
from contextvars import ContextVar
from typing import Any

import structlog

from app.config import get_settings

_trace_id: ContextVar[str | None] = ContextVar("trace_id", default=None)

#: 命中即整体打码的敏感 key
_SECRET_KEYS = {
    "api_key", "google_api_key", "openai_api_key", "authorization", "token",
    "password", "secret", "database_url", "dsn", "prompt", "instruction",
}
_URL_CRED = re.compile(r"(?P<scheme>\w+(?:\+\w+)?)://[^:/@\s]+:[^@/\s]+@")
_KEYISH = re.compile(r"\b(sk-|AIza|ghp_)[A-Za-z0-9_\-]{8,}")


def new_trace_id() -> str:
    return uuid.uuid4().hex[:16]


def set_trace_id(trace_id: str | None = None) -> str:
    tid = trace_id or new_trace_id()
    _trace_id.set(tid)
    return tid


def get_trace_id() -> str | None:
    return _trace_id.get()


def pseudonymize_user(user_id: str) -> str:
    """user_id -> 稳定假名。同一 salt 下可关联，但不可从日志反推原值。"""
    salt = get_settings().user_id_hash_salt.encode()
    return "u_" + hashlib.sha256(salt + user_id.encode()).hexdigest()[:12]


def scrub(value: Any, _depth: int = 0) -> Any:
    """递归脱敏。字符串里的连接串凭据和 key 样式串会被替换。"""
    if _depth > 6:
        return "<truncated>"
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if str(k).lower() in _SECRET_KEYS:
                out[k] = "***"
            else:
                out[k] = scrub(v, _depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [scrub(v, _depth + 1) for v in value][:50]
    if isinstance(value, str):
        s = _URL_CRED.sub(r"\g<scheme>://***:***@", value)
        s = _KEYISH.sub("***", s)
        return s if len(s) <= 500 else s[:500] + "…<truncated>"
    return value


def _scrub_processor(_logger, _name, event_dict):
    tid = get_trace_id()
    if tid and "trace_id" not in event_dict:
        event_dict["trace_id"] = tid
    return scrub(event_dict)


_configured = False


def configure_logging() -> None:
    global _configured
    if _configured:
        return
    settings = get_settings()
    logging.basicConfig(
        format="%(message)s", stream=sys.stdout,
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
    )
    renderer = (
        structlog.processors.JSONRenderer(ensure_ascii=False)
        if settings.log_format == "json"
        else structlog.dev.ConsoleRenderer()
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            _scrub_processor,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level.upper(), logging.INFO)
        ),
        cache_logger_on_first_use=True,
    )
    _configured = True


def get_logger(name: str = "smc"):
    configure_logging()
    return structlog.get_logger(name)
