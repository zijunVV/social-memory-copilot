"""pytest 全局配置。

分层原则：
- `tests/unit`        —— 不碰数据库、不碰任何模型 API。CI 里必须永远能跑。
- `tests/integration` —— 需要 Postgres。用**独立的测试库** `smc_test`，
                         自动创建 + 自动迁移，不会污染开发库。
- `tests/model`       —— 需要真实 API Key，没有就整体 skip。
"""

from __future__ import annotations

import asyncio
import os

import pytest

# 单元测试必须与本机 .env 无关：固定成确定性、零依赖的配置
os.environ.setdefault("EMBEDDING_PROVIDER", "hashing")
os.environ.setdefault("LLM_PROVIDER", "none")
os.environ.setdefault("USER_ID_HASH_SALT", "test_salt")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "integration: 需要 Postgres 测试库")
    config.addinivalue_line("markers", "model: 需要真实模型 API Key")
