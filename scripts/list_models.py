"""列出当前 GOOGLE_API_KEY 实际可用的模型（含是否支持 generateContent）。

    make list-models

用途：模型名会随时间下线/更名。与其猜，不如问 API 要一份当前有效的清单。
"""

from __future__ import annotations

import sys

from app.config import get_settings


def _list_litellm() -> int:
    """LiteLLM 路线：从内置价目表列出该 provider 的可用模型与单价。

    这份价目表随 litellm 版本一起发布，可能滞后于官方最新调价，
    只用来做数量级判断，不能当账单依据。
    """
    import litellm

    s = get_settings()
    prov = s.litellm_provider or "deepseek"
    rows = []
    for name, info in litellm.model_cost.items():
        if not name.startswith(f"{prov}/"):
            continue
        rows.append((
            name,
            (info.get("input_cost_per_token") or 0) * 1e6,
            (info.get("output_cost_per_token") or 0) * 1e6,
            bool(info.get("supports_function_calling")),
            info.get("max_input_tokens"),
        ))
    if not rows:
        print(f"litellm 的内置价目表里没有 provider「{prov}」的条目。")
        print("模型名仍然可以直接用，只是这里查不到单价。")
        return 0

    print(f"provider = {prov}（数据来自 litellm 内置价目表，可能滞后于官方调价）\n")
    print(f"  {'模型':30} {'输入 $/M':>10} {'输出 $/M':>10} {'工具调用':>8} {'上下文':>9}")
    for name, i, o, f, ctx in sorted(rows):
        print(f"  {name:30} {i:10.3f} {o:10.3f} {'✓' if f else '✗':>8} {str(ctx or '?'):>9}")
    print(f"\n当前 LITELLM_MODEL = {s.litellm_model}")
    print("⚠️  必须选「工具调用 ✓」的模型 —— 本项目的 Agent 完全依赖 function calling。")
    return 0


def main() -> int:
    s = get_settings()
    if s.llm_provider == "litellm":
        return _list_litellm()
    if not s.google_api_key:
        print("❌ GOOGLE_API_KEY 未设置。请先在 .env 里填入。")
        return 2
    try:
        from google import genai

        client = genai.Client(api_key=s.google_api_key)
        rows = []
        for m in client.models.list():
            actions = list(getattr(m, "supported_actions", None) or [])
            rows.append((m.name, "generateContent" in actions or not actions))
    except Exception as exc:
        print(f"❌ 拉取模型列表失败：{type(exc).__name__}: {str(exc)[:300]}")
        return 3

    print(f"当前 Key 可见 {len(rows)} 个模型（★ = 可用于对话）：\n")
    for name, usable in sorted(rows):
        short = name.replace("models/", "")
        print(f"  {'★' if usable else ' '} {short}")
    print(f"\n把 .env 的 LLM_MODEL 设成上面某个名字（不含 models/ 前缀），"
          f"当前是：{s.llm_model}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
