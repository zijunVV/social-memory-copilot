"""模型连通性预检：花最少的 token 确认「Key 能用、模型名有效、工具调用可用」。

    make check-model

为什么要单独做这一步：`make eval` 会跑 11 轮对话，如果 Key 错了 / 模型名过时 /
被限流，你会在浪费几分钟和一堆配额之后才看到一个含糊的报错。
这个脚本用**一次**最小调用把问题定位清楚，并区分开：
未配置 / Key 无效 / 模型名不存在 / 网络不通 / 配额耗尽。
"""

from __future__ import annotations

import asyncio
import sys

from app.config import get_settings
from app.observability.logging import configure_logging


def _diagnose(exc: Exception) -> tuple[str, list[str]]:
    """把底层异常翻译成人能直接行动的诊断。"""
    msg = str(exc)
    low = msg.lower()
    if ("api key not valid" in low or "api_key_invalid" in low or "unauthorized" in low
            or "401" in low or "authenticationerror" in low or "invalid_api_key" in low):
        return "API Key 无效", [
            "确认 .env 里的 key 没有多余的引号、空格或换行",
            "Gemini: https://aistudio.google.com/apikey",
            "DeepSeek: https://platform.deepseek.com/api_keys",
        ]
    if "insufficient" in low or "balance" in low or "余额" in msg or "402" in low:
        return "余额不足", [
            "DeepSeek 是预充值制，需要先在控制台充值",
            "https://platform.deepseek.com/top_up",
        ]
    if "not found" in low and "model" in low:
        return "模型名不存在或当前 Key 无权访问", [
            "运行 make list-models 看这个 Key 实际能用哪些模型",
            "然后把 .env 的 LLM_MODEL 改成列表里的名字",
        ]
    if "quota" in low or "resource_exhausted" in low or "429" in low:
        return "配额/限流", [
            "免费额度用完或触发速率限制，等一会儿再试",
            "或在 Google AI Studio 里检查配额",
        ]
    if any(k in low for k in ("timeout", "connection", "unreachable", "ssl", "getaddrinfo", "network")):
        return "网络不通", [
            "Google AI Studio 在部分网络下需要代理",
            "确认能访问 generativelanguage.googleapis.com",
            "或改用 LLM_PROVIDER=litellm 接一个国内可直连的模型",
        ]
    if "permission" in low or "403" in low:
        return "权限不足", ["确认该 Key 已启用 Generative Language API"]
    return f"未分类错误：{type(exc).__name__}", ["完整信息见下方"]


async def main() -> int:
    configure_logging()
    s = get_settings()

    print(f"provider = {s.llm_provider}")
    if s.llm_provider == "gemini":
        print(f"model    = {s.llm_model}")
    elif s.llm_provider == "litellm":
        print(f"model    = {s.litellm_model}（provider: {s.litellm_provider}）")

    if s.llm_provider == "none":
        print("\n⚠️  LLM_PROVIDER=none —— 系统会走离线规则链路，模型依赖指标为 N/A。")
        print("   要接真实模型，请在 .env 里设置 LLM_PROVIDER 与对应的 API Key。")
        return 1
    if s.llm_provider == "gemini" and not s.google_api_key:
        print("\n❌ LLM_PROVIDER=gemini 但 GOOGLE_API_KEY 为空。")
        print("   请在 .env 里填入：GOOGLE_API_KEY=<你的 key>")
        print("   获取地址：https://aistudio.google.com/apikey")
        return 2
    if s.llm_provider == "litellm":
        if not s.has_llm:
            env = s.litellm_key_env_name
            print(f"\n❌ LLM_PROVIDER=litellm、模型 {s.litellm_model}，但 {env} 为空。")
            print(f"   请在 .env 里填入：{env}=<你的 key>")
            if s.litellm_provider == "deepseek":
                print("   获取地址：https://platform.deepseek.com/api_keys")
                print("   注意 DeepSeek 是预充值制，需要先充值才能调用。")
            return 2

    from app.models.llm import build_llm

    model = build_llm()
    if model is None:
        print("\n❌ build_llm() 返回 None —— 配置不完整，见上方警告。")
        return 2

    # ---------- 1) 最小文本调用 ----------
    from google.adk.agents import LlmAgent
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    print("\n[1/2] 最小文本调用…", end=" ", flush=True)
    try:
        agent = LlmAgent(name="preflight", model=model, instruction="用四个字回答。", tools=[])
        svc = InMemorySessionService()
        sess = await svc.create_session(app_name="preflight", user_id="u")
        runner = Runner(app_name="preflight", agent=agent, session_service=svc)
        out, usage = [], None
        async for ev in runner.run_async(
            user_id="u", session_id=sess.id,
            new_message=types.Content(role="user", parts=[types.Part(text="说「连接正常」")]),
        ):
            for p in (ev.content.parts if ev.content else []) or []:
                if p.text:
                    out.append(p.text)
            if getattr(ev, "usage_metadata", None):
                usage = ev.usage_metadata
        print("✅")
        print(f"      模型回复：{''.join(out).strip()[:60]}")
        if usage:
            print(f"      token：prompt={getattr(usage, 'prompt_token_count', '?')} "
                  f"output={getattr(usage, 'candidates_token_count', '?')}")
        else:
            print("      ⚠️ 模型未返回 usage_metadata，报告里的 token 用量会是 N/A")
    except Exception as exc:
        print("❌")
        kind, fixes = _diagnose(exc)
        print(f"\n诊断：{kind}")
        for f in fixes:
            print(f"  · {f}")
        print(f"\n原始错误：{str(exc)[:400]}")
        return 3

    # ---------- 2) 工具调用能力 ----------
    print("[2/2] 工具调用（function calling）…", end=" ", flush=True)

    called: list[str] = []

    def ping_tool(text: str) -> dict:
        """把用户给的文本原样返回。这是一个连通性探针工具。

        Args:
            text: 要回显的文本。

        Returns:
            dict: status 与 echoed。
        """
        called.append(text)
        return {"status": "ok", "echoed": text}

    try:
        agent2 = LlmAgent(
            name="preflight_tool", model=model,
            instruction="你必须调用 ping_tool 工具，参数 text 填 hello。不要直接回答。",
            tools=[ping_tool],
        )
        svc2 = InMemorySessionService()
        sess2 = await svc2.create_session(app_name="preflight2", user_id="u")
        runner2 = Runner(app_name="preflight2", agent=agent2, session_service=svc2)
        async for _ in runner2.run_async(
            user_id="u", session_id=sess2.id,
            new_message=types.Content(role="user", parts=[types.Part(text="请调用工具")]),
        ):
            pass
        if called:
            print(f"✅  工具被调用，收到参数：{called[0]!r}")
        else:
            print("⚠️")
            print("      模型没有调用工具。评测仍可运行，但工具选择正确率会偏低。")
            print("      建议换一个 function calling 更稳的模型（如 gemini-2.5-pro）。")
    except Exception as exc:
        print("❌")
        kind, fixes = _diagnose(exc)
        print(f"      {kind}：{str(exc)[:200]}")
        return 4

    print("\n✅ 预检通过。现在可以跑：make eval")
    return 0


def cli() -> None:
    sys.exit(asyncio.run(main()))


if __name__ == "__main__":
    cli()
