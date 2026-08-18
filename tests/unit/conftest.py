"""单元测试的硬约束：**禁止任何网络访问与模型下载**。

`build_reranker("cross_encoder")` 在真实配置下会去 HuggingFace 拉 1.1GB 的模型。
单测里我们要验证的是"拉不到时能不能优雅降级"，所以直接把 HF 切到离线模式，
让下载在毫秒级失败，从而真正走到降级分支。
"""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
