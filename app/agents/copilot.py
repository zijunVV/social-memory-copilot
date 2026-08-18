"""ADK Agent 构造。

单主 Agent + 8 个工具。不拆多 Agent 的理由见 docs/implementation-plan.md。
gate 与检索做成**前置管线**而不是子 Agent，因为它们需要被独立评测。
"""

from __future__ import annotations

from typing import Callable

from google.adk.agents import LlmAgent
from google.adk.models import BaseLlm

from app.agents.prompts import build_instruction


def build_agent(
    model: BaseLlm | str,
    tools: list[Callable],
    memory_block: str | None = None,
    state_summary: str | None = None,
    name: str = "social_memory_copilot",
) -> LlmAgent:
    """每轮构造一个 Agent。

    为什么每轮重建而不是复用单例：本轮检索到的记忆要以**不可信边界**的形式
    进 instruction，而 instruction 是 Agent 的属性。每轮重建的开销只是构造一个
    Pydantic 对象，远小于一次模型调用，换来的是记忆上下文的隔离干净。
    """
    return LlmAgent(
        name=name,
        model=model,
        description="带长期记忆的社交助手：检索历史、起草消息、管理跟进提醒。",
        instruction=build_instruction(memory_block, state_summary),
        tools=list(tools),
    )
