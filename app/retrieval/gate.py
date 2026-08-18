"""意图识别 + 主动检索决策。

为什么是规则优先、LLM 可选
--------------------------
1. 这个 gate 要被**独立评测**（Precision / Recall / F1 / 不必要检索率 / 漏检率）。
   规则版是确定性的，没有 Key 也能跑出真数字，评测才可复现。
2. gate 的错误代价不对称：漏检（该查没查）会让回答凭空编造，
   误检（不该查却查了）只是多花几十毫秒。因此规则设计**偏向召回**。
3. 配了 LLM 时用 `LlmRetrievalGate` 包一层：LLM 出结构化 `RetrievalDecision`，
   解析失败或超时就回落到规则版，并把 `decided_by="fallback"` 写进 trace。

Intent 取值
-----------
greeting / recall / draft / task / memory_write / meta / other
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from app.memory.schemas import RetrievalDecision, TimeRange
from app.observability.logging import get_logger
from app.retrieval.text import normalize

log = get_logger("gate")

Intent = str

# ---- 词表：全部小写、已归一化后匹配 ----
GREETING_PATTERNS = (
    "你好", "您好", "hi", "hello", "hey", "在吗", "早上好", "晚上好", "谢谢", "thanks",
    "thank you", "good morning", "拜拜", "bye", "再见", "ok", "好的", "嗯",
)
#: 指向过去 / 指向他人 —— 这些出现就倾向检索
RECALL_CUES = (
    "之前", "以前", "上次", "上周", "上个月", "去年", "当时", "那次", "还记得", "记得",
    "说过", "提过", "聊过", "答应", "承诺", "约定", "喜欢", "偏好", "习惯", "关系",
    "认识", "同事", "朋友", "客户", "背景", "情况", "近况", "历史",
    "last time", "previously", "before", "earlier", "remember", "recall", "promised",
    "prefers", "preference", "used to", "we talked", "he said", "she said", "they said",
)
#: 要求生成对外消息 —— 必须检索
DRAFT_CUES = (
    "写一条", "写个", "写封", "起草", "草稿", "帮我发", "怎么说", "怎么开口", "怎么回",
    "重新联系", "联系一下", "打个招呼", "问候", "跟进", "回复", "措辞",
    "draft", "write a message", "reach out", "reconnect", "follow up", "how should i",
    "what should i say", "reply to",
)
#: 明确要求写入记忆
MEMORY_WRITE_CUES = (
    "请记住", "记住", "帮我记", "记一下", "备注一下", "remember that", "note that",
    "keep in mind", "save this",
)
#: 强待办信号：出现这些词时，意图一定是"建提醒"，优先级高于 draft。
#: 否则"提醒我下周**跟进** Lina"会因为命中 draft 线索"跟进"而被判成起草消息。
STRONG_TASK_CUES = ("提醒我", "提醒", "别忘", "待办", "记得提醒", "remind me", "reminder", "todo")

#: 提醒 / 待办
TASK_CUES = (
    "提醒", "待办", "别忘", "下周", "明天", "后天", "安排", "日程",
    "remind", "reminder", "todo", "follow-up on", "next week", "tomorrow",
)
#: 元问题：问系统自己
META_CUES = (
    "你能做什么", "有哪些记忆", "我的记忆", "列出", "查看记忆", "删掉", "删除",
    "what can you do", "list my", "show my memories",
)

_TIME_PATTERNS: tuple[tuple[str, int], ...] = (
    ("上周", 7), ("last week", 7), ("上个月", 31), ("last month", 31),
    ("最近", 30), ("recently", 30), ("去年", 365), ("last year", 365),
)

_MEMORY_TYPE_CUES: dict[str, tuple[str, ...]] = {
    "preference": ("喜欢", "偏好", "习惯", "口味", "风格", "prefers", "preference", "likes"),
    "commitment": ("答应", "承诺", "约定", "欠", "说好", "promised", "committed", "owe"),
    "event": ("上次", "那次", "上周", "发生", "见面", "聊过", "met", "happened", "event"),
    "relationship": ("关系", "认识", "同事", "朋友", "客户", "老板", "colleague", "friend"),
    "person_profile": ("是谁", "背景", "做什么的", "who is", "background"),
    "interaction_summary": ("近况", "最近怎么样", "summary", "catch up"),
}


_ASCII_CUE = re.compile(r"^[a-z0-9 \'-]+$")


def _cue_in(text: str, cue: str) -> bool:
    """CJK 线索直接子串匹配；ASCII 线索必须按词边界匹配。

    否则 "hi there" 会命中代词 "her"、"nothing" 会命中 "no" —— 这类子串误判
    在中英混排里非常容易发生，而且极难从最终回答倒推回来。
    """
    if _ASCII_CUE.match(cue):
        return re.search(rf"(?<![a-z0-9]){re.escape(cue)}(?![a-z0-9])", text) is not None
    return cue in text


def _hit(text: str, cues: tuple[str, ...]) -> list[str]:
    return [c for c in cues if _cue_in(text, c)]


def classify_intent(user_text: str) -> Intent:
    t = normalize(user_text)
    if not t:
        return "other"
    # 纯问候：短且只有问候词
    if len(t) <= 12 and any(t == g or t.startswith(g) for g in GREETING_PATTERNS):
        if not (_hit(t, RECALL_CUES) or _hit(t, DRAFT_CUES)):
            return "greeting"
    if _hit(t, MEMORY_WRITE_CUES):
        return "memory_write"
    if _hit(t, STRONG_TASK_CUES):
        return "task"
    if _hit(t, DRAFT_CUES):
        return "draft"
    if _hit(t, TASK_CUES) and not _hit(t, RECALL_CUES):
        return "task"
    if _hit(t, META_CUES):
        return "meta"
    if _hit(t, RECALL_CUES):
        return "recall"
    return "other"


@dataclass
class GateContext:
    """gate 需要的会话上下文。"""

    #: 该用户已知的人物名（display_name + aliases），用于人名过滤
    known_person_names: dict[str, str] = None  # normalized_name -> person_id
    #: 会话里"当前联系人"，用于消解"她/他/这个人"
    current_person_id: str | None = None
    current_person_name: str | None = None

    def __post_init__(self) -> None:
        if self.known_person_names is None:
            self.known_person_names = {}


#: 疑问标记：句子在索取信息而非提供信息
_INTERROGATIVE = re.compile(r"[？?]|什么|怎么|如何|哪些|哪个|是否|多少|why|what|how|which|when|who")

_PRONOUNS = ("她", "他", "他们", "她们", "这个人", "那个人", "对方", "them", "her", "him", "they")


class RuleRetrievalGate:
    """确定性检索决策。偏向召回，每条决策都带 `reason`。"""

    name = "rule"

    def decide(self, user_text: str, ctx: GateContext | None = None) -> RetrievalDecision:
        ctx = ctx or GateContext()
        raw = user_text or ""
        t = normalize(raw)
        intent = classify_intent(raw)
        reasons: list[str] = [f"intent={intent}"]

        person_id, person_name = self._resolve_person(t, ctx, reasons)

        # ---- 硬规则：必须检索 ----
        if intent == "draft":
            # 刻意**不收窄** memory_types：起草消息既要事件也要偏好，
            # 收窄成 event 会让语气推断拿不到 preference 记忆。
            # 也**不加时间窗**："上周说在招聘，怎么联系她"里的"上周"限定的是那个事件，
            # 不该把这个人两年前形成的沟通偏好一起滤掉 —— 偏好是无时效的。
            return self._yes(raw, person_id, person_name, t, reasons,
                             "要求生成对外消息，必须基于历史记忆", narrow=False)
        # ---- 硬规则：不检索 ----
        if intent == "greeting":
            return RetrievalDecision(
                should_retrieve=False, reason="；".join(reasons + ["纯问候，无需检索"]),
                decided_by="rule",
            )
        if intent == "memory_write":
            # 明确要求"记住"时，用户是在**提供**事实而不是**索取**事实。
            # 去重/冲突检测由写入路径自己做点查，不需要走语义检索。
            # 例外：同一句里还夹带疑问（"记住她喜欢直接沟通，那上次那件事呢？"）。
            if not _INTERROGATIVE.search(t):
                return RetrievalDecision(
                    should_retrieve=False,
                    reason="；".join(reasons + ["用户在陈述新事实，走写入路径，不需要先检索"]),
                    decided_by="rule",
                )
            reasons.append("写入语句中夹带疑问")
        if intent == "meta":
            return RetrievalDecision(
                should_retrieve=False,
                reason="；".join(reasons + ["元问题，走记忆管理接口而非语义检索"]),
                decided_by="rule",
            )

        # ---- 软信号 ----
        cues = _hit(t, RECALL_CUES)
        if cues:
            reasons.append(f"命中回忆线索 {cues[:3]}")
            return self._yes(raw, person_id, person_name, t, reasons, "涉及过去/他人/偏好/承诺")
        if person_id or person_name:
            return self._yes(raw, person_id, person_name, t, reasons, "提到了已知联系人")
        if intent == "task":
            return RetrievalDecision(
                should_retrieve=False,
                reason="；".join(reasons + ["纯待办操作，无历史依赖"]), decided_by="rule",
            )

        # 兜底：短句且无任何线索 → 不查；长句（可能含隐含指代）→ 查
        if len(t) < 8:
            return RetrievalDecision(
                should_retrieve=False, reason="；".join(reasons + ["短句且无历史线索"]),
                decided_by="rule",
            )
        return self._yes(raw, person_id, person_name, t, reasons,
                         "无明确线索但语句较长，按偏召回策略检索")

    # ---------- 内部 ----------

    def _resolve_person(
        self, t: str, ctx: GateContext, reasons: list[str]
    ) -> tuple[str | None, str | None]:
        for norm_name, pid in ctx.known_person_names.items():
            if norm_name and norm_name in t:
                reasons.append(f"人名命中 {norm_name}")
                return pid, norm_name
        if any(_cue_in(t, p) for p in _PRONOUNS) and ctx.current_person_id:
            reasons.append(f"代词消解到当前联系人 {ctx.current_person_name}")
            return ctx.current_person_id, ctx.current_person_name
        return None, None

    def _yes(
        self, raw: str, person_id: str | None, person_name: str | None,
        t: str, reasons: list[str], why: str, narrow: bool = True,
    ) -> RetrievalDecision:
        return RetrievalDecision(
            should_retrieve=True,
            rewritten_query=self._rewrite(raw, person_name),
            person_filter=person_id,
            memory_types=self._memory_types(t) if narrow else [],
            time_range=self._time_range(t) if narrow else None,
            reason="；".join(reasons + [why]),
            decided_by="rule",
        )

    @staticmethod
    def _rewrite(raw: str, person_name: str | None) -> str:
        """查询改写：去掉对检索无用的祈使外壳，补上人名。

        刻意保守 —— 改写过度会丢信息，这里只做"去壳 + 补人名"两件事。
        """
        q = raw.strip()
        for prefix in ("请问", "帮我", "我想", "你能不能", "能不能", "请", "can you", "could you", "please"):
            if normalize(q).startswith(prefix):
                q = q[len(prefix):].strip("，, ")
        if person_name and normalize(person_name) not in normalize(q):
            q = f"{person_name} {q}"
        return q or raw

    @staticmethod
    def _memory_types(t: str) -> list[str]:
        types = [mt for mt, cues in _MEMORY_TYPE_CUES.items() if _hit(t, cues)]
        # 不做过度收窄：命中 >=3 类等于没收窄，干脆不过滤
        return types if 0 < len(types) <= 2 else []

    @staticmethod
    def _time_range(t: str) -> TimeRange | None:
        for cue, days in _TIME_PATTERNS:
            if cue in t:
                now = datetime.now(timezone.utc)
                return TimeRange(start=now - timedelta(days=days * 1.5), end=None)
        return None


SYSTEM_GATE_PROMPT = """你是一个检索决策器。判断回答用户这句话是否需要检索长期记忆。
只输出 JSON，字段：should_retrieve(bool), rewritten_query(str), person_filter(str|null),
memory_types(list), reason(str)。
规则：纯问候不检索；涉及过去、某个人、偏好、承诺、历史事件时检索；
要求根据历史生成消息时必须检索。"""


class LlmRetrievalGate:
    """LLM 决策 + 规则兜底。没有可用模型时构造函数直接拒绝，由调用方用规则版。"""

    name = "llm"

    def __init__(self, llm, fallback: RuleRetrievalGate | None = None) -> None:
        self.llm = llm
        self.fallback = fallback or RuleRetrievalGate()

    async def decide(self, user_text: str, ctx: GateContext | None = None) -> RetrievalDecision:
        try:
            raw = await self.llm.complete_json(SYSTEM_GATE_PROMPT, user_text)
            data = json.loads(raw) if isinstance(raw, str) else raw
            decision = RetrievalDecision(
                should_retrieve=bool(data["should_retrieve"]),
                rewritten_query=str(data.get("rewritten_query") or user_text),
                person_filter=data.get("person_filter"),
                memory_types=[m for m in (data.get("memory_types") or [])],
                reason=str(data.get("reason") or "llm decision"),
                decided_by="llm",
            )
            return decision
        except Exception as exc:
            log.warning("gate_llm_failed_fallback_to_rule", error=str(exc)[:200])
            d = self.fallback.decide(user_text, ctx)
            d.decided_by = "fallback"
            d.reason = f"LLM 决策失败，回落规则：{d.reason}"
            return d
