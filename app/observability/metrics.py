"""轻量计时与每轮 trace 收集器。不引入 Prometheus —— MVP 用不上。"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


@contextmanager
def timed(sink: dict[str, float], key: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        sink[key] = round((time.perf_counter() - t0) * 1000, 2)


@dataclass
class TurnTrace:
    """一轮对话的完整可观测记录。字段与 README/评测口径一一对应。"""

    trace_id: str
    session_id: str
    user_pseudonym: str
    intent: str | None = None
    retrieval_decision: dict[str, Any] | None = None
    latencies_ms: dict[str, float] = field(default_factory=dict)
    lexical_count: int = 0
    vector_count: int = 0
    fused_count: int = 0
    rerank_count: int = 0
    reranker_used: str | None = None
    selected_memory_ids: list[str] = field(default_factory=list)
    #: 本轮记忆从哪来：pipeline（gate 触发的混合检索）/ tool:xxx（Agent 主动调工具）/ None
    memory_source: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    token_usage: dict[str, int] | None = None
    error_category: str | None = None

    def record_tool(self, name: str, status: str, latency_ms: float, error: str | None = None) -> None:
        self.tool_calls.append(
            {"tool": name, "status": status, "latency_ms": round(latency_ms, 2), "error": error}
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "user": self.user_pseudonym,
            "intent": self.intent,
            "retrieval_decision": self.retrieval_decision,
            "latencies_ms": self.latencies_ms,
            "counts": {
                "lexical": self.lexical_count, "vector": self.vector_count,
                "fused": self.fused_count, "rerank": self.rerank_count,
            },
            "reranker_used": self.reranker_used,
            "selected_memory_ids": self.selected_memory_ids,
            "memory_source": self.memory_source,
            "tool_calls": self.tool_calls,
            "token_usage": self.token_usage,
            "error_category": self.error_category,
        }
