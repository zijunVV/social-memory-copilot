"""OpenAI 兼容端点的 ADK 模型实现（用 httpx 直连，不依赖 litellm）。

为什么不用 ADK 自带的 `LiteLlm`
--------------------------------
`LiteLlm` 很全面（3200+ 行，覆盖媒体、推理块、流式、十几家 provider），
但它把 `litellm` 拖进依赖，**解压后 113MB**。Vercel Serverless 的函数上限是
250MB，装了 litellm 就进不去（实测：带 litellm 330MB / 不带 193MB）。

本模块只覆盖这个项目真正用到的子集：
- 纯文本消息
- 工具声明与工具调用（function calling）
- token 用量回填

不覆盖：媒体、推理块、流式、自动重试。需要那些能力时应该用回 `LiteLlm`。

适用于任何 OpenAI 兼容的 `/chat/completions`：DeepSeek、Moonshot、
通义（兼容模式）、硅基流动、本地 vLLM 等。
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

import httpx
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.genai import types

from app.observability.logging import get_logger

log = get_logger("openai_compat")


# --------------------------------------------------------------- 请求转换

def _tool_declarations(llm_request: LlmRequest) -> list[dict[str, Any]]:
    """把 ADK 的 FunctionDeclaration 转成 OpenAI 的 tools。

    ADK 2.x 用 `parameters_json_schema` 承载参数（新路径），
    老字段 `parameters` 仍可能出现，两个都要兜住。
    """
    out: list[dict[str, Any]] = []
    cfg = llm_request.config
    for tool in (getattr(cfg, "tools", None) or []):
        for decl in (getattr(tool, "function_declarations", None) or []):
            schema = decl.parameters_json_schema
            if schema is None and decl.parameters is not None:
                schema = decl.parameters.model_dump(exclude_none=True, mode="json")
            out.append({
                "type": "function",
                "function": {
                    "name": decl.name,
                    "description": decl.description or "",
                    "parameters": schema or {"type": "object", "properties": {}},
                },
            })
    return out


def _messages(llm_request: LlmRequest) -> list[dict[str, Any]]:
    """ADK contents → OpenAI messages。

    要点：assistant 的 tool_calls 与后续 role="tool" 的结果必须靠同一个
    `tool_call_id` 串起来，否则模型看不懂上一轮工具返回了什么。
    ADK 的 FunctionCall/FunctionResponse 各自带 id，直接复用。
    """
    msgs: list[dict[str, Any]] = []

    sys_inst = getattr(llm_request.config, "system_instruction", None)
    if sys_inst:
        text = sys_inst if isinstance(sys_inst, str) else str(sys_inst)
        msgs.append({"role": "system", "content": text})

    for content in (llm_request.contents or []):
        role = content.role or "user"
        texts: list[str] = []
        tool_calls: list[dict[str, Any]] = []

        for part in (content.parts or []):
            if part.function_response is not None:
                fr = part.function_response
                msgs.append({
                    "role": "tool",
                    "tool_call_id": fr.id or fr.name or "call_0",
                    "content": json.dumps(fr.response, ensure_ascii=False, default=str),
                })
            elif part.function_call is not None:
                fc = part.function_call
                tool_calls.append({
                    "id": fc.id or f"call_{len(tool_calls)}",
                    "type": "function",
                    "function": {
                        "name": fc.name,
                        "arguments": json.dumps(dict(fc.args or {}), ensure_ascii=False),
                    },
                })
            elif part.text:
                texts.append(part.text)

        if tool_calls:
            msgs.append({"role": "assistant",
                         "content": "\n".join(texts) or None,
                         "tool_calls": tool_calls})
        elif texts:
            msgs.append({"role": "assistant" if role == "model" else "user",
                         "content": "\n".join(texts)})

    return msgs


# --------------------------------------------------------------- 响应转换

def _to_llm_response(payload: dict[str, Any]) -> LlmResponse:
    choices = payload.get("choices") or []
    if not choices:
        return LlmResponse(error_code="empty_response",
                           error_message="模型没有返回任何 choice")
    message = choices[0].get("message") or {}
    parts: list[types.Part] = []

    for tc in (message.get("tool_calls") or []):
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except json.JSONDecodeError:
            # 模型偶尔会吐出不合法 JSON。不要让整轮崩掉 ——
            # 传空参数进去，工具层的 Pydantic 校验会返回结构化错误，
            # 模型下一轮还有机会自我纠正。
            log.warning("tool_args_not_json", name=fn.get("name"), raw=str(raw_args)[:120])
            args = {}
        parts.append(types.Part(function_call=types.FunctionCall(
            id=tc.get("id"), name=fn.get("name") or "", args=args)))

    if message.get("content"):
        parts.append(types.Part(text=message["content"]))

    if not parts:
        parts.append(types.Part(text=""))

    usage = payload.get("usage") or {}
    return LlmResponse(
        content=types.Content(role="model", parts=parts),
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=usage.get("prompt_tokens"),
            candidates_token_count=usage.get("completion_tokens"),
            total_token_count=usage.get("total_tokens"),
        ) if usage else None,
    )


# --------------------------------------------------------------- 模型

class OpenAICompatLlm(BaseLlm):
    """任何 OpenAI 兼容 `/chat/completions` 端点的 ADK 模型。"""

    base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    temperature: float | None = None
    timeout_s: float = 60.0
    max_retries: int = 2

    @classmethod
    def supported_models(cls) -> list[str]:
        return []

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": _messages(llm_request),
            "stream": False,
        }
        tools = _tool_declarations(llm_request)
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        temp = self.temperature
        cfg_temp = getattr(llm_request.config, "temperature", None)
        if cfg_temp is not None:
            temp = cfg_temp
        if temp is not None:
            body["temperature"] = temp

        last_err: Exception | None = None
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await client.post(
                        f"{self.base_url.rstrip('/')}/chat/completions",
                        headers={"Authorization": f"Bearer {self.api_key}",
                                 "Content-Type": "application/json"},
                        json=body,
                    )
                    if resp.status_code >= 400:
                        detail = resp.text[:300]
                        # 4xx 基本是配置问题（key/模型名/参数），重试没有意义
                        if resp.status_code < 500 and resp.status_code != 429:
                            yield LlmResponse(
                                error_code=f"http_{resp.status_code}",
                                error_message=f"模型接口返回 {resp.status_code}: {detail}")
                            return
                        raise httpx.HTTPStatusError(detail, request=resp.request, response=resp)
                    yield _to_llm_response(resp.json())
                    return
                except Exception as exc:
                    last_err = exc
                    if attempt >= self.max_retries:
                        break
                    log.warning("llm_retry", attempt=attempt + 1, error=str(exc)[:150])

        yield LlmResponse(error_code="request_failed",
                          error_message=f"调用模型失败: {type(last_err).__name__}: {last_err}"[:300])
