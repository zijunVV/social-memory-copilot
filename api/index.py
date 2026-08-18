"""Vercel Serverless 入口。

Vercel 的 Python runtime 会在 `api/` 下找模块级的 ASGI 应用对象并直接托管，
所以这里只需要把已有的 FastAPI app 暴露出来 —— 业务代码一行不用改。

与本地/容器部署的差异全部通过环境变量表达（见 vercel.json）：
- `EMBEDDING_PROVIDER=hashing`   —— 装不下 torch（518MB），换零依赖向量
- `TOKENIZER=regex`              —— 装不下 jieba（43MB），换内置正则 bigram
- `LLM_PROVIDER=openai_compat`   —— 装不下 litellm（113MB），换自研 httpx 客户端
- `DB_POOL_MODE=serverless`      —— 每请求开关连接，避免占满 Supabase 连接数

这些降级的实测质量代价写在 README 与 docs/deploy-vercel.md 里，没有藏。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Vercel 的工作目录是仓库根，但保险起见显式加入，避免 `app` 包找不到
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 兜底：即使 vercel.json 的 env 没生效，也不要在 serverless 上尝试加载本地大模型
os.environ.setdefault("EMBEDDING_PROVIDER", "hashing")
os.environ.setdefault("TOKENIZER", "regex")
os.environ.setdefault("DB_POOL_MODE", "serverless")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from app.api.main import app  # noqa: E402

__all__ = ["app"]
