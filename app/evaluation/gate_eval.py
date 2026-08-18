"""主动检索 gate 的评测。

正类定义为"应该检索"。因此：
- 不必要检索率 = FP / 实际不该检索的总数   （浪费）
- 应检索但漏检率 = FN / 实际该检索的总数   （危险：会导致模型编造）

两者的代价不对称，报告里会分别列出，而不是只给一个 F1。
"""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.evaluation.datasets import GATE_CASES
from app.evaluation.metrics import latency_summary, precision_recall_f1
from app.memory.repository import PersonRepository
from app.retrieval.gate import GateContext, RuleRetrievalGate
from app.retrieval.text import normalize


async def build_gate_context(session: AsyncSession, user_id: str) -> GateContext:
    persons = await PersonRepository(session).list_all(user_id)
    names: dict[str, str] = {}
    for p in persons:
        names[p.normalized_name] = p.id
        for a in p.aliases or []:
            names[normalize(a)] = p.id
    return GateContext(known_person_names=names)


async def run(session: AsyncSession, user_id: str) -> dict[str, Any]:
    gate = RuleRetrievalGate()
    ctx = await build_gate_context(session, user_id)

    tp = fp = tn = fn = 0
    errors: list[dict[str, Any]] = []
    lat: list[float] = []

    for case in GATE_CASES:
        t0 = time.perf_counter()
        d = gate.decide(case.text, ctx)
        lat.append((time.perf_counter() - t0) * 1000)
        pred, gold = d.should_retrieve, case.should_retrieve
        if pred and gold:
            tp += 1
        elif pred and not gold:
            fp += 1
            errors.append({"type": "unnecessary_retrieval", "text": case.text,
                           "note": case.note, "reason": d.reason})
        elif not pred and gold:
            fn += 1
            errors.append({"type": "missed_retrieval", "text": case.text,
                           "note": case.note, "reason": d.reason})
        else:
            tn += 1

    p, r, f1 = precision_recall_f1(tp, fp, fn)
    n_neg, n_pos = tn + fp, tp + fn
    return {
        "gate": "rule",
        "n_cases": len(GATE_CASES),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "metrics": {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "accuracy": round((tp + tn) / len(GATE_CASES), 4),
            "unnecessary_retrieval_rate": round(fp / n_neg, 4) if n_neg else 0.0,
            "missed_retrieval_rate": round(fn / n_pos, 4) if n_pos else 0.0,
        },
        "latency_ms": latency_summary(lat),
        "errors": errors,
    }
