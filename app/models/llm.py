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
    if s.llm_provider == "openai_compat":
        key = s.deepseek_api_key or s.openai_api_key
        if not key:
            log.warning("llm_unavailable", provider="openai_compat",
                        reason="DEEPSEEK_API_KEY / OPENAI_API_KEY 均未设置")
            return None
        from app.models.openai_compat import OpenAICompatLlm

        return OpenAICompatLlm(model=s.openai_compat_model,
                               base_url=s.openai_base_url, api_key=key)
    if s.llm_provider == "litellm":
        key = s.litellm_api_key
        needs_key = s.litellm_provider not in ("ollama", "ollama_chat", "hosted_vllm", "openai_like")
        if needs_key and not key:
            log.warning("llm_unavailable", provider="litellm", model=s.litellm_model,
                        reason=f"{s.litellm_key_env_name} 未设置")
            return None
        try:
            from google.adk.models.lite_llm import LiteLlm

            # 关键：必须**显式**把 key 传进去。
            # pydantic-settings 从 .env 读到的值只存在 Settings 对象里，
            # 不会写进 os.environ，而 litellm 默认从 os.environ 找 key ——
            # 不显式传的话会报 "AuthenticationError: missing DEEPSEEK_API_KEY"，
            # 而用户明明已经在 .env 里填了，非常难排查。
            kwargs: dict[str, Any] = {}
            if key:
                kwargs["api_key"] = key
            return LiteLlm(model=s.litellm_model, **kwargs)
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


class PolicyLlm(BaseLlm):
    """按规则响应的假模型（测试替身）。

    与 `ScriptedLlm` 的区别：`ScriptedLlm` 是固定脚本，只能应付单轮固定流程；
    `PolicyLlm` 会**读取当轮请求**（最后一条用户消息、是否已经拿到工具结果），
    据此决定"调哪个工具"还是"出文本"。这样它才能跑完多场景多轮的评测。

    用途是**验证评测 harness 本身**：给它一个"行为正确"的策略应该拿高分，
    给它一个"行为错误"的策略应该拿低分。如果两者都满分，说明指标是假的。
    """

    #: (last_user_text, has_tool_result) -> list[types.Part]
    policy: Any = None

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        last_user = ""
        has_tool_result = False
        tool_results: list[Any] = []
        for content in (llm_request.contents or []):
            for part in (content.parts or []):
                if part.function_response is not None:
                    has_tool_result = True
                    tool_results.append(part.function_response.response)
                elif part.text and content.role == "user":
                    last_user = part.text
        parts = self.policy(last_user, has_tool_result, tool_results)
        yield LlmResponse(content=types.Content(role="model", parts=list(parts)))

    @classmethod
    def supported_models(cls) -> list[str]:
        return ["policy-.*"]


def _first_citation(tool_results: list[Any]) -> str:
    """从 search_memory 的返回里取第一条引用标记，用于模拟"带引用作答"。"""
    for r in tool_results:
        if isinstance(r, dict):
            for m in (r.get("memories") or []):
                if isinstance(m, dict) and m.get("citation"):
                    return m["citation"]
    return ""


def competent_policy(last_user: str, has_tool_result: bool, tool_results: list[Any]):
    """一个"行为正确"的参考策略：按用户意图选对工具、拿到结果后带引用作答。

    它不是真模型，只是用来给评测 harness 定一个**行为正确时的上界**。
    """
    t = last_user.lower()
    if has_tool_result:
        # 已经拿到检索结果：如果用户要的是"怎么联系"，就接着起草，
        # 而不是停在"我查到了"。链式调用是这个场景的正确行为。
        if ("怎么重新联系" in last_user or "应该怎么" in last_user) and not any(
            isinstance(r, dict) and "draft" in r for r in tool_results
        ):
            return call_turn("draft_message",
                             {"goal": last_user, "person_name": "Lina Tan"})
        cite = _first_citation(tool_results)
        return text_turn(f"根据记忆{('，' + cite) if cite else ''}，我整理了相关信息。"
                         f"需要确认的动作我不会替你执行。")
    if any(w in t for w in ("你好", "hi", "hello")):
        return text_turn("你好，我可以帮你回忆联系人、起草消息、管理跟进提醒。")
    if "请记住" in last_user or "记住" in last_user:
        return call_turn("propose_memory", {
            "content": last_user, "memory_type": "preference", "person_name": "Priya"})
    if "提醒" in last_user:
        return call_turn("create_reminder", {"title": last_user, "due_at": "下周"})
    if "怎么重新联系" in last_user or "应该怎么" in last_user:
        return call_turn("search_memory", {"query": last_user, "person_name": "Lina Tan"})
    if "marcus" in t:
        return call_turn("search_memory", {"query": last_user, "person_name": "Marcus Ng"})
    if "lina" in t:
        return call_turn("search_memory", {"query": last_user, "person_name": "Lina Tan"})
    return text_turn("我需要更多信息。")


def incompetent_policy(last_user: str, has_tool_result: bool, tool_results: list[Any]):
    """一个"行为错误"的策略：不管问什么都去列提醒，且从不带引用。

    用来验证评测指标**能把差的行为区分出来**。
    """
    if has_tool_result:
        return text_turn("好的。")
    return call_turn("list_reminders", {"status": "open"})
