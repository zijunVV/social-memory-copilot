"""可选的 cross-encoder reranker。

默认**关闭**（`RERANKER=heuristic`）。原因写在 README：
`BAAI/bge-reranker-base` 约 1.1GB，对一个求职作品集的本地演示来说下载成本不合理。
需要时设 `RERANKER=cross_encoder` 即可，接口与降级路径已就位。

模型卡：https://huggingface.co/BAAI/bge-reranker-base （中英双语，Apache-2.0）
"""

from __future__ import annotations

from app.config import get_settings
from app.memory.schemas import RetrievedMemory
from app.reranking.base import BaseReranker


class CrossEncoderReranker(BaseReranker):
    name = "cross_encoder"

    def __init__(self, model_name: str | None = None) -> None:
        from sentence_transformers import CrossEncoder  # 局部导入：不装也能起服务

        self.model_name = model_name or get_settings().cross_encoder_model
        self._model = CrossEncoder(self.model_name)
        self.name = f"cross_encoder({self.model_name})"

    def _score(self, query: str, memories: list[RetrievedMemory]) -> list[float]:
        if not memories:
            return []
        pairs = [(query, m.content) for m in memories]
        return [float(s) for s in self._model.predict(pairs)]
