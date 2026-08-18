"""集中配置。所有模型、Key、数据库地址都只能从环境变量来，代码里不出现任何密钥。"""

from __future__ import annotations

from functools import lru_cache
from typing import ClassVar, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LlmProvider = Literal["none", "gemini", "litellm", "openai_compat"]
EmbeddingProvider = Literal["hashing", "sentence_transformers", "gemini", "litellm"]
RerankerKind = Literal["noop", "heuristic", "cross_encoder"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    # ---------- 应用 ----------
    app_name: str = "social_memory_copilot"
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    #: 日志里 user_id 只出现盐哈希后的假名，永不出现原值
    user_id_hash_salt: str = "change_me_local_dev_salt"

    # ---------- 数据库 ----------
    database_url: str = "postgresql+psycopg://smc:smc_local_dev_only@localhost:55432/smc"
    #: serverless（Vercel）下每个实例生命周期极短，长连接池只会耗尽数据库连接数。
    #: 设 serverless 时用 NullPool：每次请求开/关连接，交给 Supabase 的 pooler 兜。
    db_pool_mode: Literal["standard", "serverless"] = "standard"

    # ---------- 模型 ----------
    llm_provider: LlmProvider = "none"
    llm_model: str = "gemini-2.5-flash"
    litellm_model: str = "deepseek/deepseek-chat"
    #: openai_compat：不依赖 litellm 的轻量路径（Vercel 用它，省 113MB）
    openai_base_url: str = "https://api.deepseek.com/v1"
    openai_compat_model: str = "deepseek-chat"
    google_api_key: str | None = None
    #: LiteLLM 各家的 Key。pydantic-settings 只填充这些字段，**不会**写进 os.environ，
    #: 所以 build_llm() 必须显式把 key 传给 LiteLlm —— 否则 litellm 在
    #: os.environ 里找不到 key，会报一个和配置无关的误导性错误。
    deepseek_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    dashscope_api_key: str | None = None
    moonshot_api_key: str | None = None

    embedding_provider: EmbeddingProvider = "hashing"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    #: pgvector 列宽。改动后必须重建迁移，否则写入会被数据库拒绝。
    embedding_dim: int = 384

    #: auto = 有 jieba 就用 jieba，否则回退正则；也可强制指定。
    #: Vercel 部署因体积上限装不下 jieba（43MB），强制 regex。
    tokenizer: Literal["auto", "jieba", "regex"] = "auto"

    reranker: RerankerKind = "heuristic"
    cross_encoder_model: str = "BAAI/bge-reranker-base"
    #: 送进 reranker 的候选条数上限（越大越准也越慢）
    rerank_top_k: int = 20

    # ---------- 检索 ----------
    #: BM25 单路召回条数
    bm25_top_k: int = 30
    #: 向量单路召回条数
    vector_top_k: int = 30
    #: RRF 平滑常数 k。取 60 是 Cormack 等人 2009 原始论文的取值，
    #: 作用是压低头部名次的边际收益，让两路都进前列的文档胜出。
    rrf_k: int = 60
    #: 最终交给 Agent 的记忆条数。太多会稀释 prompt 并放大注入面。
    final_top_k: int = 8
    #: BM25 词频饱和参数，1.2 是标准取值
    bm25_k1: float = 1.2
    #: BM25 文档长度归一强度，0.75 是标准取值
    bm25_b: float = 0.75

    # ---------- 透明调权 ----------
    #: 时间衰减半衰期（天）：occurred_at 每过这么久，recency 分减半
    recency_half_life_days: float = 180.0
    #: 以下三个权重是"在归一化相关性之上的加法微调"，
    #: 总和刻意 <= 0.25，保证任何情况下都翻不动核心相关性的排序主序。
    score_w_recency: float = 0.10
    score_w_importance: float = 0.10
    score_w_confidence: float = 0.05
    #: 查询里出现的人名与记忆的 person 精确匹配时的加分
    person_exact_match_boost: float = 0.15

    #: 一次性 seed 端点的令牌。**留空则该端点直接 404**（默认关闭）。
    #: 仅用于给新部署灌演示数据，只会写入两个 demo 用户。
    admin_token: str | None = None

    # ---------- 记忆策略 ----------
    auto_confirm_explicit_memory: bool = False

    # ---------- 测试 ----------
    test_database_url: str | None = Field(default=None)

    #: LiteLLM 模型名前缀 -> 该 provider 需要的 Key 字段名
    LITELLM_KEY_FIELDS: ClassVar[dict[str, str]] = {
        "deepseek": "deepseek_api_key",
        "openai": "openai_api_key",
        "anthropic": "anthropic_api_key",
        "dashscope": "dashscope_api_key",
        "qwen": "dashscope_api_key",
        "moonshot": "moonshot_api_key",
    }

    @property
    def litellm_provider(self) -> str:
        """从 `deepseek/deepseek-chat` 里取出 `deepseek`。"""
        return self.litellm_model.split("/", 1)[0] if "/" in self.litellm_model else ""

    @property
    def litellm_api_key(self) -> str | None:
        """按模型前缀取出对应的 Key。本地端点（ollama）不需要 Key。"""
        field = self.LITELLM_KEY_FIELDS.get(self.litellm_provider)
        return getattr(self, field, None) if field else None

    @property
    def litellm_key_env_name(self) -> str:
        """给报错信息用：告诉用户该在 .env 里填哪个变量名。"""
        field = self.LITELLM_KEY_FIELDS.get(self.litellm_provider)
        return field.upper() if field else f"{self.litellm_provider.upper()}_API_KEY"

    @property
    def has_llm(self) -> bool:
        if self.llm_provider == "none":
            return False
        if self.llm_provider == "gemini":
            return bool(self.google_api_key)
        if self.llm_provider == "openai_compat":
            return bool(self.deepseek_api_key or self.openai_api_key)
        if self.llm_provider == "litellm":
            # 本地端点无需 Key；其余必须有 Key，否则视为不可用
            if self.litellm_provider in ("ollama", "ollama_chat", "hosted_vllm", "openai_like"):
                return True
            return bool(self.litellm_api_key)
        return False

    @property
    def sync_database_url(self) -> str:
        return self.database_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reload_settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()
