"""Embedding provider 抽象。

四种实现，全部通过环境变量切换：
- hashing               : 确定性哈希向量。零下载零 Key，永远可用。语义弱，评测会如实反映。
- sentence_transformers : 本地多语言小模型（默认 paraphrase-multilingual-MiniLM-L12-v2，384 维，
                          公开模型卡 https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2）
- gemini                : gemini-embedding-001，需 GOOGLE_API_KEY
- litellm               : 任何 LiteLLM 兼容 embedding 端点

任何 provider 初始化失败都降级到 hashing 并记录 warning —— 不允许因为 embedding
不可用就让整个系统起不来。
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol, runtime_checkable

from app.config import get_settings
from app.observability.logging import get_logger

log = get_logger("embeddings")


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


def _l2(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(v * v for v in vec))
    return [v / n for v in vec] if n > 0 else vec


class HashingEmbedder:
    """token 级 hashing trick + L2 归一。

    诚实说明：这是**词袋的降维投影**，不是语义模型。同义但不同词的句子相似度接近 0。
    它的价值是让整条流水线（写入/索引/检索/评测）在没有任何模型的机器上可复现地跑通，
    评测报告里会明确标出用的是哪个 provider。
    """

    name = "hashing"

    def __init__(self, dim: int | None = None) -> None:
        self.dim = dim or get_settings().embedding_dim
        from app.retrieval.text import get_tokenizer

        self._tok = get_tokenizer()

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for tok in self._tok.tokenize(text):
                h = hashlib.blake2b(tok.encode(), digest_size=8).digest()
                idx = int.from_bytes(h[:4], "big") % self.dim
                sign = 1.0 if h[4] & 1 else -1.0
                vec[idx] += sign
            out.append(_l2(vec))
        return out


class SentenceTransformerEmbedder:
    name = "sentence_transformers"

    def __init__(self, model_name: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        s = get_settings()
        self.model_name = model_name or s.embedding_model
        # 优先只用本地缓存加载：模型一旦下载过就不该再依赖网络。
        # 不这么做的话，HF Hub 不可达时 sentence-transformers 会对每个配置文件
        # 做 HEAD 请求并重试 5 次，导致启动挂几分钟——而权重明明就在本地。
        try:
            self._model = SentenceTransformer(self.model_name, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(self.model_name)
        self.dim = int(getattr(self._model, "get_embedding_dimension", self._model.get_sentence_embedding_dimension)())
        if self.dim != s.embedding_dim:
            raise ValueError(
                f"模型维度 {self.dim} 与 EMBEDDING_DIM={s.embedding_dim} 不一致；"
                "请修改 EMBEDDING_DIM 并重建迁移，或换一个同维模型。"
            )

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, v)) for v in vecs]


class GeminiEmbedder:
    name = "gemini"

    def __init__(self) -> None:
        from google import genai

        s = get_settings()
        if not s.google_api_key:
            raise ValueError("GOOGLE_API_KEY 未设置")
        self._client = genai.Client(api_key=s.google_api_key)
        self.model_name = "gemini-embedding-001"
        self.dim = s.embedding_dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        from google.genai import types

        resp = self._client.models.embed_content(
            model=self.model_name,
            contents=texts,
            config=types.EmbedContentConfig(output_dimensionality=self.dim),
        )
        return [_l2(list(e.values)) for e in resp.embeddings]


class LiteLlmEmbedder:
    name = "litellm"

    def __init__(self) -> None:
        import litellm

        self._litellm = litellm
        s = get_settings()
        self.model_name = s.embedding_model
        self.dim = s.embedding_dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._litellm.embedding(model=self.model_name, input=texts)
        return [_l2(list(d["embedding"])) for d in resp["data"]]


_cache: Embedder | None = None


def build_embedder(provider: str | None = None) -> Embedder:
    s = get_settings()
    provider = provider or s.embedding_provider
    try:
        if provider == "sentence_transformers":
            return SentenceTransformerEmbedder()
        if provider == "gemini":
            return GeminiEmbedder()
        if provider == "litellm":
            return LiteLlmEmbedder()
        return HashingEmbedder()
    except Exception as exc:
        log.warning("embedder_fallback", requested=provider, error=str(exc)[:200])
        return HashingEmbedder()


def get_embedder() -> Embedder:
    global _cache
    if _cache is None:
        _cache = build_embedder()
        log.info("embedder_ready", provider=_cache.name, dim=_cache.dim)
    return _cache


def warmup_embedder() -> Embedder:
    """显式预热。

    必须在测量任何延迟之前调用：本地模型第一次 encode 会触发权重加载（实测约 16 秒），
    如果不预热，这段时间会被算进"向量检索延迟"，让报告里的数字完全失真。
    API 启动和评测入口都会先调它。
    """
    e = get_embedder()
    e.embed(["warmup"])
    return e


def reset_embedder() -> None:
    global _cache
    _cache = None


def _quiet_hf_logging() -> None:
    """把 HuggingFace / sentence-transformers 的 HTTP 与进度噪音压到 WARNING。"""
    import logging as _logging

    for name in ("httpx", "sentence_transformers", "transformers", "huggingface_hub"):
        _logging.getLogger(name).setLevel(_logging.WARNING)


_quiet_hf_logging()
