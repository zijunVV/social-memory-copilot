"""LLM provider 抽象。

三种模式：
- `none`   ：不调模型。`build_llm()` 返回 None，编排层走确定性回退（见 orchestrator）。
- `gemini` ：ADK 原生 `Gemini`，模型名走 `LLM_MODEL`。
- `litellm`：ADK 的 `LiteLlm` 包装，可接 openai / anthropic / ollama 等。

测试用的 `ScriptedLlm` 也放在这里：它实现 `BaseLlm`，按预设脚本逐条吐 Part，
让 Agent 循环、工具调用、状态写入在**没有任何付费 API** 的情况下可完整测试。
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.genai import types

from app.config import get_settings
from app.observability.logging import get_logger

log = get_logger("llm")


def build_llm() -> BaseLlm | str | None:
    """按配置返回 ADK 能接受的 model。没有可用模型时返回 None。"""
    s = get_settings()
    if s.llm_provider == "none":
        return None
    if s.llm_provider == "gemini":
        if not s.google_api_key:
            log.warning("llm_unavailable", provider="gemini", reason="GOOGLE_API_KEY 未设置")
            return None
        from google.adk.models.google_llm import Gemini

        return Gemini(model=s.llm_model)
    if s.llm_provider == "litellm":
        try:
            from google.adk.models.lite_llm import LiteLlm

            return LiteLlm(model=s.litellm_model)
        except Exception as exc:
            log.warning("llm_unavailable", provider="litellm", error=str(exc)[:200])
            return None
    return None


class ScriptedLlm(BaseLlm):
    """测试与演示用的确定性模型。

    `script` 是一个 `list[list[types.Part]]`：每次被调用弹出一轮的 parts。
    脚本耗尽后返回一句固定文本，避免测试因越界而报难懂的错。
    """

    script: list[list[types.Part]] = []
    calls: int = 0
    seen_requests: list[Any] = []

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        idx = self.calls
        self.calls += 1
        try:
            self.seen_requests.append(llm_request)
        except Exception:  # pragma: no cover
            pass
        parts = self.script[idx] if idx < len(self.script) else [types.Part(text="(脚本已结束)")]
        yield LlmResponse(content=types.Content(role="model", parts=list(parts)))

    @classmethod
    def supported_models(cls) -> list[str]:
        return ["scripted-.*"]


def text_turn(text: str) -> list[types.Part]:
    return [types.Part(text=text)]


def call_turn(name: str, args: dict[str, Any]) -> list[types.Part]:
    return [types.Part(function_call=types.FunctionCall(name=name, args=args))]
