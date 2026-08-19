"""一轮对话的完整编排：

  意图识别 → 检索决策 → 混合检索 → 组装带边界的上下文
  → ADK Agent 推理与工具调用 → HITL 拦截 → 写状态/trace

没有配置 LLM 时走 `_offline_turn()`：一条确定性的规则链路，
把检索、引用、草稿、待确认动作全部走通。它不是"假装有模型"，
返回里会明确标注 `mode="offline_rule"`，评测报告也据此把
Agent 端到端指标标为 N/A 而不是编造数字。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from google.genai import types
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.copilot import build_agent
from app.config import get_settings
from app.memory.actions import ActionRepository
from app.memory.repository import PersonRepository
from app.memory.schemas import MemoryContext, RetrievalDecision
from app.models.llm import build_llm
from app.observability.logging import get_logger, new_trace_id, pseudonymize_user, set_trace_id
from app.observability.metrics import TurnTrace
from app.retrieval.context import render_context
from app.retrieval.gate import GateContext, RuleRetrievalGate, classify_intent
from app.retrieval.pipeline import HybridRetrievalPipeline
from app.retrieval.text import normalize
from app.tools.deps import StateKeys, ToolDeps
from app.tools.toolset import build_tools

log = get_logger("orchestrator")

#: 用户表达"确认"的说法
CONFIRM_WORDS = ("确认", "确定", "好的", "可以", "对", "是的", "保存", "yes", "ok", "confirm", "sure", "好")
#: 用户表达"拒绝"的说法
REJECT_WORDS = ("取消", "不用", "不要", "算了", "别", "拒绝", "no", "cancel", "nope")


@dataclass
class TurnResult:
    reply: str
    trace: TurnTrace
    decision: RetrievalDecision
    memory_context: MemoryContext | None
    pending_action: dict[str, Any] | None = None
    state: dict[str, Any] = field(default_factory=dict)
    mode: str = "adk_agent"
    events: list[dict[str, Any]] = field(default_factory=list)
    #: Agent 通过工具（search_memory / get_person_context）读到的记忆。
    #: 与 gate 触发的 memory_context 是两条独立路径，引用面板必须两者都显示，
    #: 否则回复里的 [mem:xxxx] 会指向一个空面板 —— 溯源等于没做。
    tool_memories: list[Any] = field(default_factory=list)

    def _all_citations(self) -> list[Any]:
        """合并两条记忆来源并去重，保持 pipeline 结果在前。"""
        out, seen = [], set()
        for m in (self.memory_context.memories if self.memory_context else []):
            out.append(m); seen.add(m.memory_id)
        for m in self.tool_memories:
            if m.memory_id not in seen:
                m.adjustments.setdefault("_source", "tool")
                out.append(m); seen.add(m.memory_id)
        return out

    def _memory_access(self) -> dict[str, Any]:
        """本轮到底有没有读记忆、怎么读的。

        `retrieval.should_retrieve` 只说明 **gate 有没有触发预检索**，
        它为 false 时 Agent 仍可能主动调工具去读记忆（例如问"关于某人有什么"
        走的是按 person 点查而不是语义检索）。把两者分开报，
        避免 UI 上出现"未触发检索"却引用了 20 条记忆这种自相矛盾的显示。
        """
        pipeline_n = len(self.memory_context.memories) if self.memory_context else 0
        tool_n = len([m for m in self.tool_memories
                      if m.memory_id not in {x.memory_id for x in
                                             (self.memory_context.memories if self.memory_context else [])}])
        total = pipeline_n + tool_n
        return {
            "total": total,
            "via_pipeline": pipeline_n,
            "via_tool": tool_n,
            "source": self.trace.memory_source or ("pipeline" if pipeline_n else None),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "reply": self.reply,
            "mode": self.mode,
            "trace": self.trace.to_dict(),
            "retrieval": {
                "should_retrieve": self.decision.should_retrieve,
                "reason": self.decision.reason,
                "decided_by": self.decision.decided_by,
                "rewritten_query": self.decision.rewritten_query,
                "person_filter": self.decision.person_filter,
                "memory_types": list(self.decision.memory_types),
            },
            "memory_access": self._memory_access(),
            "citations": [
                {
                    "memory_id": m.memory_id, "citation": m.citation(), "content": m.content,
                    "memory_type": m.memory_type, "person_name": m.person_name,
                    "lexical_rank": m.lexical_rank, "vector_rank": m.vector_rank,
                    "fusion_score": m.fusion_score, "rerank_score": m.rerank_score,
                    "final_score": m.final_score, "adjustments": m.adjustments,
                    "source": m.adjustments.get("_source", "pipeline"),
                }
                for m in self._all_citations()
            ],
            "pending_action": self.pending_action,
            "state": self.state,
            "events": self.events,
        }


class Orchestrator:
    def __init__(self, session: AsyncSession, adk_session_service=None, app_name: str | None = None) -> None:
        self.s = session
        self.settings = get_settings()
        self.app_name = app_name or self.settings.app_name
        self.adk_sessions = adk_session_service
        self.gate = RuleRetrievalGate()

    # ------------------------------------------------------------------ 主入口

    async def handle_turn(
        self,
        user_id: str,
        session_id: str,
        user_text: str,
        *,
        state: dict[str, Any] | None = None,
        model_override=None,
        temperature: float | None = None,
    ) -> TurnResult:
        trace_id = set_trace_id(new_trace_id())
        trace = TurnTrace(
            trace_id=trace_id, session_id=session_id, user_pseudonym=pseudonymize_user(user_id)
        )
        state = dict(state or {})
        t_total = time.perf_counter()

        # ---- 0. 未决动作优先：用户说"确认/取消/改成…"时不重启任务 ----
        resumed = await self._maybe_resume_pending(user_id, session_id, user_text, state, trace)
        if resumed is not None:
            trace.latencies_ms["total_ms"] = round((time.perf_counter() - t_total) * 1000, 2)
            return resumed

        # ---- 1. 意图 + 检索决策 ----
        gate_ctx = await self._gate_context(user_id, state)
        t0 = time.perf_counter()
        decision = self.gate.decide(user_text, gate_ctx)
        trace.latencies_ms["gate_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        trace.intent = classify_intent(user_text)
        trace.retrieval_decision = decision.model_dump(mode="json")

        # ---- 2. 混合检索 ----
        mem_ctx = MemoryContext(decision=decision, memories=[])
        if decision.should_retrieve:
            pipeline = HybridRetrievalPipeline(self.s)
            mem_ctx = await pipeline.retrieve(decision, user_id)
            trace.latencies_ms.update(mem_ctx.latencies_ms)
            trace.selected_memory_ids = [m.memory_id for m in mem_ctx.memories]
            trace.lexical_count = mem_ctx.counts.get("lexical", 0)
            trace.vector_count = mem_ctx.counts.get("vector", 0)
            trace.fused_count = mem_ctx.counts.get("fused", 0)
            trace.rerank_count = len(mem_ctx.memories)
            trace.reranker_used = mem_ctx.reranker_used
            if mem_ctx.memories:
                state[StateKeys.LAST_RETRIEVAL] = {
                    "query": decision.rewritten_query,
                    "memory_ids": trace.selected_memory_ids,
                }
                _track_current_person(state, mem_ctx.memories)
                _track_current_topic(state, mem_ctx.memories)

        # ---- 3. 推理 ----
        deps = ToolDeps(session=self.s, user_id=user_id, session_id=session_id, trace=trace)
        deps.last_memories = list(mem_ctx.memories)
        deps.default_person_id = decision.person_filter or gate_ctx.current_person_id
        deps.default_person_name = (
            next((m.person_name for m in mem_ctx.memories
                  if m.person_id == deps.default_person_id), None)
            or gate_ctx.current_person_name
        )
        tools = build_tools(deps)
        model = model_override if model_override is not None else build_llm()

        if model is None:
            result = await self._offline_turn(user_text, decision, mem_ctx, deps, tools, state, trace)
        else:
            result = await self._adk_turn(
                model, user_text, decision, mem_ctx, deps, tools, state, trace,
                user_id, session_id, temperature,
            )

        trace.latencies_ms["total_ms"] = round((time.perf_counter() - t_total) * 1000, 2)
        log.info("turn_done", **{k: v for k, v in trace.to_dict().items() if k != "retrieval_decision"})
        return result

    # ------------------------------------------------------------------ ADK 路径

    async def _adk_turn(
        self, model, user_text, decision, mem_ctx, deps, tools, state, trace,
        user_id, session_id, temperature=None,
    ) -> TurnResult:
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService

        memory_block = render_context(mem_ctx) if decision.should_retrieve else None
        agent = build_agent(model, tools, memory_block, self._state_summary(state),
                            temperature=temperature)

        session_service = self.adk_sessions or InMemorySessionService()
        runner = Runner(app_name=self.app_name, agent=agent, session_service=session_service)

        adk_session = await session_service.get_session(
            app_name=self.app_name, user_id=user_id, session_id=session_id
        )
        if adk_session is None:
            adk_session = await session_service.create_session(
                app_name=self.app_name, user_id=user_id, session_id=session_id, state=state
            )

        reply_parts: list[str] = []
        events: list[dict[str, Any]] = []
        # 模型可能**不抛异常**地返回错误：BaseLlm 的实现可以直接产出带 error_code 的
        # LlmResponse（`app/models/openai_compat.py` 遇到 4xx 就是这么做的）。
        # 只 catch 异常会让这类失败静默退化成「模型没有产生文本回复」——
        # 用户看不出发生了什么，排查时也没有线索。
        stream_error: str | None = None
        t0 = time.perf_counter()
        try:
            async for ev in runner.run_async(
                user_id=user_id, session_id=adk_session.id,
                new_message=types.Content(role="user", parts=[types.Part(text=user_text)]),
            ):
                if getattr(ev, "error_code", None):
                    stream_error = f"{ev.error_code}: {getattr(ev, 'error_message', '') or ''}"
                events.append(_summarize_event(ev))
                if ev.content and ev.content.parts:
                    for p in ev.content.parts:
                        if p.text:
                            reply_parts.append(p.text)
                if getattr(ev, "usage_metadata", None):
                    um = ev.usage_metadata
                    trace.token_usage = {
                        "prompt": getattr(um, "prompt_token_count", 0) or 0,
                        "candidates": getattr(um, "candidates_token_count", 0) or 0,
                        "total": getattr(um, "total_token_count", 0) or 0,
                    }
        except Exception as exc:
            category, message = classify_model_error(exc)
            trace.error_category = category
            log.warning("adk_run_failed", category=category, error=str(exc)[:300])
            return TurnResult(
                reply=message, trace=trace, decision=decision, memory_context=mem_ctx,
                state=state, mode="adk_agent_error", events=events,
                tool_memories=list(deps.last_memories),
            )
        trace.latencies_ms["model_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        if stream_error and not any(p.strip() for p in reply_parts):
            category, message = classify_model_error(RuntimeError(stream_error))
            trace.error_category = category
            log.warning("adk_stream_error", category=category, error=stream_error[:300])
            return TurnResult(
                reply=message, trace=trace, decision=decision, memory_context=mem_ctx,
                state=state, mode="adk_agent_error", events=events,
                tool_memories=list(deps.last_memories),
            )

        # Agent 通过工具读到的记忆同样要更新"当前联系人"。
        # 不更新的话会有个很隐蔽的断链：上一轮问「关于 Lina 有什么」走 get_person_context
        # （gate 判 meta 不跑混合检索），current_person_id 一直是空；
        # 下一轮说「她之前答应过我什么」就无从消解，检索退化成把所有人的承诺捞一遍。
        if deps.last_memories:
            _track_current_person(state, deps.last_memories)
            _track_current_topic(state, deps.last_memories)

        pending = await self._latest_pending(deps.user_id, session_id, state)
        state[StateKeys.LAST_TOOL_CALLS] = [c["tool"] for c in trace.tool_calls]
        return TurnResult(
            reply="\n".join(p for p in reply_parts if p.strip()) or "(模型没有产生文本回复)",
            trace=trace, decision=decision, memory_context=mem_ctx,
            pending_action=pending, state=state, mode="adk_agent", events=events,
            tool_memories=list(deps.last_memories),
        )

    # ------------------------------------------------------------------ 离线路径

    async def _offline_turn(
        self, user_text, decision, mem_ctx, deps, tools, state, trace
    ) -> TurnResult:
        """没有 LLM 时的确定性链路。

        它覆盖的是同一套工具和同一套 HITL 规则，只是"选哪个工具"由规则决定
        而不是模型决定。这样离线环境下 1–10 号演示场景全部可跑，
        而 Agent 的**工具选择质量**指标则如实标 N/A。
        """
        by_name = {f.__name__: f for f in tools}
        intent = trace.intent or classify_intent(user_text)
        t = normalize(user_text)
        cites = " ".join(m.citation() for m in mem_ctx.memories[:3])
        pending = None
        lines: list[str] = []

        if intent == "greeting":
            lines.append("你好，我是 Social Memory Copilot。我可以帮你记住联系人的偏好和约定、"
                         "回忆过往对话、起草消息、管理跟进提醒。")
        elif intent == "memory_write":
            res = await by_name["propose_memory"](
                content=user_text, memory_type=_guess_memory_type(t),
                person_name=_guess_person(t, mem_ctx), confidence=0.9,
                importance=0.6,
            )
            if res.get("status") == "awaiting_confirmation":
                state.setdefault(StateKeys.PENDING_MEMORY_IDS, []).append(res["memory_id"])
                lines.append(f"我记下了：「{user_text}」\n"
                             f"这条会先存为待确认（{res['memory_id'][:8]}）。要保存进长期记忆吗？")
            else:
                lines.append(f"登记失败：{res.get('message')}")
        elif intent == "draft":
            person = _guess_person(t, mem_ctx)
            if person:
                res = await by_name["draft_message"](
                    goal=user_text, person_name=person,
                )
                if res.get("status") == "ok":
                    lines.append(f"根据检索到的记忆，我起草了一条（语气：{res['tone']}）：\n\n{res['draft']}")
                    lines.append("\n这只是草稿，我不会替你发送。要我顺手建一条跟进提醒吗？")
                else:
                    lines.append(res.get("message", "起草失败"))
            else:
                lines.append("你想联系谁？我需要先确认联系人才能起草。")
        elif intent == "task":
            res = await by_name["create_reminder"](
                title=user_text, due_at=_guess_due(t),
            )
            if res.get("status") == "awaiting_confirmation":
                pending = {"action_id": res["action_id"], "action_type": "create_reminder",
                           "preview": res["preview"]}
                state[StateKeys.PENDING_ACTION_ID] = res["action_id"]
                lines.append(f"我准备创建提醒：「{res['preview']['title']}」"
                             f"{'（' + res['preview']['due_at'][:10] + '）' if res['preview']['due_at'] else ''}。\n"
                             f"**还没有创建** —— 确认后我才会写入。要确认吗？")
            else:
                lines.append(res.get("message", "创建失败"))
        elif intent == "meta":
            res = await by_name["list_reminders"](status="open")
            lines.append(f"你当前有 {res['count']} 条待跟进事项。"
                         + ("\n" + "\n".join(f"- {r['title']}" for r in res["reminders"][:5])
                            if res["count"] else ""))
        elif mem_ctx.memories:
            lines.append("我查到这些相关记忆：")
            for m in mem_ctx.memories[:4]:
                when = m.occurred_at.date().isoformat() if m.occurred_at else "时间不详"
                lines.append(f"- {m.content}（{m.person_name or '未知联系人'}，{when}）{m.citation()}")
            lines.append("\n需要我据此起草一条消息，或者建个跟进提醒吗？")
        elif decision.should_retrieve:
            lines.append("我在长期记忆里没有找到相关内容。要不要先告诉我一些背景，我记下来？")
        else:
            lines.append("我需要更多信息才能帮上忙。你可以告诉我某位联系人的情况，或者问我他们的历史。")

        if deps.last_memories:
            _track_current_person(state, deps.last_memories)
            _track_current_topic(state, deps.last_memories)
        if not pending:
            pending = await self._latest_pending(deps.user_id, deps.session_id, state)
        state[StateKeys.LAST_TOOL_CALLS] = [c["tool"] for c in trace.tool_calls]
        return TurnResult(
            reply="\n".join(lines), trace=trace, decision=decision, memory_context=mem_ctx,
            pending_action=pending, state=state, mode="offline_rule",
            tool_memories=list(deps.last_memories),
        )

    # ------------------------------------------------------------------ HITL 续跑

    async def _maybe_resume_pending(
        self, user_id, session_id, user_text, state, trace
    ) -> TurnResult | None:
        """用户说"确认/取消/改成…"时，接着那条未决动作走，而不是重启整个任务。"""
        repo = ActionRepository(self.s)
        action = await repo.latest_proposed(user_id, session_id)
        if action is None:
            action = await repo.latest_proposed(user_id)  # 跨会话恢复
        if action is None:
            return None

        t = normalize(user_text)
        decision = RetrievalDecision(
            should_retrieve=False, reason="存在未决动作，本轮走确认流程", decided_by="rule"
        )
        trace.intent = "hitl_response"

        if any(w in t for w in CONFIRM_WORDS) and len(t) <= 20:
            from app.services.action_executor import ActionExecutor

            done = await ActionExecutor(self.s).confirm_and_execute(user_id, action.id)
            trace.record_tool("action_execute", done.status, 0.0, done.error)
            state.pop(StateKeys.PENDING_ACTION_ID, None)
            reply = (
                f"已创建。{_describe_result(done)}"
                if done.status == "executed"
                else f"执行失败了：{done.error}"
            )
            return TurnResult(
                reply=reply, trace=trace, decision=decision, memory_context=None,
                pending_action={"action_id": done.id, "status": done.status, "result": done.result},
                state=state, mode="hitl_confirm",
            )

        if any(w in t for w in REJECT_WORDS) and len(t) <= 20:
            rejected = await repo.transition(user_id, action.id, "rejected")
            trace.record_tool("action_reject", "rejected", 0.0)
            state.pop(StateKeys.PENDING_ACTION_ID, None)
            return TurnResult(
                reply="好，已取消，没有创建任何东西。", trace=trace, decision=decision,
                memory_context=None,
                pending_action={"action_id": rejected.id, "status": rejected.status},
                state=state, mode="hitl_reject",
            )

        # "改成明天下午" —— 修改参数并重新提议，保留原任务上下文
        new_due = _guess_due(t)
        if new_due and action.action_type == "create_reminder":
            await repo.transition(user_id, action.id, "rejected")
            from app.tools.toolset import parse_due

            payload = dict(action.payload or {})
            parsed = parse_due(new_due)
            payload["due_at"] = parsed.isoformat() if parsed else None
            fresh = await repo.propose(
                user_id, action.action_type, payload, session_id=session_id,
                hint=f"（已改期）{action.hint or ''}",
            )
            state[StateKeys.PENDING_ACTION_ID] = fresh.id
            trace.record_tool("action_amend", "proposed", 0.0)
            return TurnResult(
                reply=f"好，改成 {parsed.date() if parsed else new_due}。"
                      f"提醒内容还是「{payload.get('title')}」。确认创建吗？",
                trace=trace, decision=decision, memory_context=None,
                pending_action={"action_id": fresh.id, "action_type": fresh.action_type,
                                "preview": payload},
                state=state, mode="hitl_amend",
            )
        return None

    # ------------------------------------------------------------------ 辅助

    async def _gate_context(self, user_id: str, state: dict[str, Any]) -> GateContext:
        persons = await PersonRepository(self.s).list_all(user_id)
        names: dict[str, str] = {}
        for p in persons:
            names[p.normalized_name] = p.id
            for a in p.aliases or []:
                names[normalize(a)] = p.id
        return GateContext(
            known_person_names=names,
            current_person_id=state.get(StateKeys.CURRENT_PERSON_ID),
            current_person_name=state.get(StateKeys.CURRENT_PERSON_NAME),
        )

    async def _latest_pending(self, user_id, session_id, state) -> dict[str, Any] | None:
        action = await ActionRepository(self.s).latest_proposed(user_id, session_id)
        if action is None:
            return None
        state[StateKeys.PENDING_ACTION_ID] = action.id
        return {
            "action_id": action.id, "action_type": action.action_type,
            "preview": action.payload, "hint": action.hint, "status": action.status,
        }

    @staticmethod
    def _state_summary(state: dict[str, Any]) -> str:
        keep = {
            "当前联系人": state.get(StateKeys.CURRENT_PERSON_NAME),
            "当前目标": state.get(StateKeys.CURRENT_GOAL),
            "未决动作": state.get(StateKeys.PENDING_ACTION_ID),
            "待确认记忆": state.get(StateKeys.PENDING_MEMORY_IDS),
        }
        lines = [f"- {k}: {v}" for k, v in keep.items() if v]

        # 事件指代：光把内容摆出来不够，模型不会自己想到要拿它去填工具参数。
        # 必须**显式说明这条状态该怎么用**，否则它照样反问「这件事是指什么」。
        topic = state.get(StateKeys.LAST_TOPIC)
        if topic:
            tid = state.get(StateKeys.LAST_TOPIC_ID)
            cite = f"[mem:{tid[:8]}]" if tid else ""
            lines.append(f"- 上一轮谈到的事：{topic} {cite}".rstrip())
            lines.append(
                "  ↑ 用户接下来说「这件事 / 那件事 / 这个」时，指的就是它。"
                "直接拿它去填工具参数（例如提醒的标题），**不要反问用户「这件事是指什么」**。"
            )
        return "\n".join(lines) if lines else "（新会话，暂无上下文）"


# ---------------------------------------------------------------- 小工具

#: 错误特征 → (归类, 给用户看的话)。
#: 原则：**只在重试真的可能有用时才建议重试**。
#: 之前统一回「可以再说一次吗？」，遇到密钥失效这类问题等于让用户白试一万次 ——
#: 建议一个必然无效的动作，比不给建议更糟。
_ERROR_RULES: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("authentication", "api key", "unauthorized", "401", "invalid_api_key"),
     "auth",
     "我这边连不上语言模型：密钥无效或已过期。这个重试也没用，需要维护者更新配置。\n"
     "不过检索功能是好的 —— 你仍然可以在右侧面板浏览和管理记忆。"),
    (("insufficient", "balance", "quota", "402", "billing"),
     "quota",
     "语言模型的额度用完了，需要维护者充值后才能继续对话。\n"
     "右侧的记忆浏览和管理不受影响。"),
    (("rate limit", "429", "too many requests"),
     "rate_limit",
     "请求太频繁被限流了。等十几秒再发一次通常就好。"),
    (("timeout", "timed out", "deadline"),
     "timeout",
     "这次模型响应超时了。再发一次通常就能成功。"),
    (("connection", "unreachable", "getaddrinfo", "ssl", "network"),
     "network",
     "网络连不上模型服务。稍等片刻重试；如果一直失败，可能是服务端网络问题。"),
)


def classify_model_error(exc: Exception) -> tuple[str, str]:
    """把底层异常翻译成「归类 + 给用户的话」。

    归类进 trace 供评测统计；给用户的话必须包含**下一步该做什么**，
    而且不能建议无效的动作（例如密钥失效时叫人重试）。
    """
    blob = f"{type(exc).__name__} {exc}".lower()
    for keys, category, message in _ERROR_RULES:
        if any(k in blob for k in keys):
            return category, message
    return type(exc).__name__, (
        "抱歉，这轮处理出错了。可以换个说法再试一次；如果一直失败，就是后端有问题。"
    )


def _track_current_person(state: dict[str, Any], memories: list) -> None:
    """把"这一轮主要在聊谁"写进短期状态，供下一轮消解「她/他/这个人」。

    取**出现次数最多**的人物，而不是简单取第一条：混合检索的结果常常掺着
    别人的干扰项，只看第一条会被单条噪声带偏。次数相同时取排名靠前的那个。
    """
    from collections import Counter

    counts: Counter = Counter()
    first_pos: dict[str, int] = {}
    names: dict[str, str] = {}
    for i, m in enumerate(memories):
        pid = getattr(m, "person_id", None)
        if not pid:
            continue
        counts[pid] += 1
        first_pos.setdefault(pid, i)
        if getattr(m, "person_name", None):
            names[pid] = m.person_name
    if not counts:
        return
    best = min(counts, key=lambda p: (-counts[p], first_pos[p]))
    state[StateKeys.CURRENT_PERSON_ID] = best
    if names.get(best):
        state[StateKeys.CURRENT_PERSON_NAME] = names[best]


#: 能被「做掉 / 跟进 / 办了」的记忆类型 —— 只有"事"才可能是「这件事」的指代对象。
#: 偏好和人物档案不是事，指代它们没有意义。
_ACTIONABLE_TYPES = ("commitment", "event", "interaction_summary")

#: 事件指代词。人物指代在 gate 里处理（`_PRONOUNS`），这里管的是"事"。
EVENT_ANAPHORA = (
    "这件事", "那件事", "这事", "那事", "这个事", "那个事",
    "这件", "此事", "这项", "上面这", "刚才那",
    "this task", "that task", "this one", "it",
)


def _track_current_topic(state: dict[str, Any], memories: list) -> None:
    """记住"这一轮谈的是哪件事"，供下一轮消解「这件事」。

    只从**可执行类型**（承诺/事件/互动摘要）里取，且取排名最靠前的那条：
    用户说「把这件事做掉」时，指的一定是件能做的事，不会是"某人喜欢直接沟通"。

    这条状态是 `multi_turn_recall_then_reminder` 场景三次全败的直接原因 ——
    人物指代（她/他）早就打通了，事件指代一直没做，模型只能反问
    「"这件事"我还不清楚是指什么」。
    """
    for m in memories:
        if getattr(m, "memory_type", None) in _ACTIONABLE_TYPES:
            content = (getattr(m, "content", "") or "").strip()
            if not content:
                continue
            state[StateKeys.LAST_TOPIC] = content[:120]
            state[StateKeys.LAST_TOPIC_ID] = getattr(m, "memory_id", None)
            return


def _summarize_event(ev) -> dict[str, Any]:
    out: dict[str, Any] = {"author": ev.author}
    calls, responses, texts = [], [], []
    for p in (ev.content.parts if ev.content else []) or []:
        if p.function_call:
            calls.append({"name": p.function_call.name, "args": dict(p.function_call.args or {})})
        elif p.function_response:
            resp = p.function_response.response or {}
            responses.append({"name": p.function_response.name,
                              "status": resp.get("status") if isinstance(resp, dict) else None})
        elif p.text:
            texts.append(p.text)
    if calls:
        out["tool_calls"] = calls
    if responses:
        out["tool_results"] = responses
    if texts:
        out["text"] = " ".join(texts)[:500]
    return out


def _describe_result(action) -> str:
    r = action.result or {}
    if "title" in r:
        return f"提醒「{r['title']}」" + (f"，到期 {r['due_at'][:10]}" if r.get("due_at") else "")
    return ""


_TYPE_HINTS = (
    ("preference", ("喜欢", "偏好", "习惯", "prefers", "likes")),
    ("commitment", ("答应", "承诺", "约好", "promised")),
    ("relationship", ("同事", "朋友", "客户", "老板", "colleague", "friend")),
    ("event", ("上次", "上周", "见面", "聊了", "met")),
)


def _guess_memory_type(t: str) -> str:
    for mt, cues in _TYPE_HINTS:
        if any(c in t for c in cues):
            return mt
    return "person_profile"


def _guess_person(t: str, mem_ctx: MemoryContext) -> str | None:
    for m in mem_ctx.memories:
        if m.person_name and normalize(m.person_name) in t:
            return m.person_name
    return mem_ctx.memories[0].person_name if mem_ctx.memories else None


_DUE_WORDS = ("明天", "后天", "下周", "tomorrow", "next week", "今天", "today", "下个月")


def _guess_due(t: str) -> str | None:
    for w in _DUE_WORDS:
        if w in t:
            return w
    return None
