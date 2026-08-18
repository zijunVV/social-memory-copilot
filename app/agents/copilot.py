"""ADK Agent 构造。

单主 Agent + 8 个工具。不拆多 Agent 的理由见 docs/implementation-plan.md。
gate 与检索做成**前置管线**而不是子 Agent，因为它们需要被独立评测。
"""

from __future__ import annotations

from typing import Callable

from google.adk.agents import LlmAgent
from google.adk.models import BaseLlm
from google.genai import types

from app.agents.prompts import build_instruction


def build_agent(
    model: BaseLlm | str,
    tools: list[Callable],
    memory_block: str | None = None,
    state_summary: str | None = None,
    name: str = "social_memory_copilot",
    temperature: float | None = None,
) -> LlmAgent:
    """每轮构造一个 Agent。

    `temperature` 只在**评测**时传 0：评测要可复现，同一份输入必须给出同一个结果，
    否则今天 0.67 明天 0.75 没法判断是改动生效还是采样波动。线上不设，用模型默认值。

    为什么每轮重建而不是复用单例：本轮检索到的记忆要以**不可信边界**的形式
    进 instruction，而 instruction 是 Agent 的属性。每轮重建的开销只是构造一个
    Pydantic 对象，远小于一次模型调用，换来的是记忆上下文的隔离干净。
    """
    cfg = (
        types.GenerateContentConfig(temperature=temperature)
        if temperature is not None else None
    )
    return LlmAgent(
        name=name,
        model=model,
        generate_content_config=cfg,
        description="带长期记忆的社交助手：检索历史、起草消息、管理跟进提醒。",
        instruction=build_instruction(memory_block, state_summary),
        tools=list(tools),
    )
