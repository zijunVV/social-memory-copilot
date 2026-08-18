"""按配置构造 reranker，并保证**永远拿得到一个可用实例**。

降级链： cross_encoder ──失败──► heuristic ──失败──► noop
"""

from __future__ import annotations

from app.config import get_settings
from app.observability.logging import get_logger
from app.reranking.base import BaseReranker, NoOpReranker
from app.reranking.heuristic import HeuristicReranker

log = get_logger("rerank")


def build_reranker(
    kind: str | None = None, person_names: dict[str, str] | None = None
) -> BaseReranker:
    kind = kind or get_settings().reranker
    if kind == "noop":
        return NoOpReranker()
    if kind == "cross_encoder":
        try:
            from app.reranking.cross_encoder import CrossEncoderReranker

            return CrossEncoderReranker()
        except Exception as exc:
            log.warning("reranker_unavailable_fallback", requested=kind, error=str(exc)[:200])
            return HeuristicReranker(person_names)
    try:
        return HeuristicReranker(person_names)
    except Exception as exc:  # pragma: no cover
        log.warning("reranker_unavailable_fallback", requested=kind, error=str(exc)[:200])
        return NoOpReranker()
