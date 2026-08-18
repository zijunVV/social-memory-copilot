"""零依赖的启发式 reranker。

它不是神经网络，但也不是占位符 —— 它算的是四个可解释的信号：

1. **词项覆盖率**：查询 token 有多少比例出现在记忆里（精确匹配，抗 embedding 幻觉）
2. **人名精确命中**：查询里的人名与记忆归属人物一致时加分（RAG 里最常见的错人问题）
3. **连续片段匹配**：查询中最长公共子串的相对长度（短语级信号，BM25 的词袋丢掉的）
4. **融合名次先验**：保留 RRF 的原始意见，权重最低

它的定位是"**始终可用**的真实现"：即使 cross-encoder 关掉或下不动，
系统仍然有一个比 NoOp 强的重排层，而且每一项贡献都能在 trace 里看到。
局限：它对同义改写无能为力（那是 cross-encoder 的活），评测会如实体现。
"""

from __future__ import annotations

from app.memory.schemas import RetrievedMemory
from app.reranking.base import BaseReranker
from app.retrieval.text import get_tokenizer, normalize

W_COVERAGE = 0.45
W_PERSON = 0.25
W_SUBSTRING = 0.20
W_PRIOR = 0.10


def _longest_common_substring_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    best, prev = 0, [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best / len(a)


class HeuristicReranker(BaseReranker):
    name = "heuristic"

    def __init__(self, person_names: dict[str, str] | None = None) -> None:
        #: person_id -> display_name，用于人名精确命中
        self.person_names = person_names or {}
        self._tok = get_tokenizer()

    def _score(self, query: str, memories: list[RetrievedMemory]) -> list[float]:
        q_norm = normalize(query)
        q_terms = set(self._tok.tokenize(query))
        n = len(memories)
        out: list[float] = []
        for i, m in enumerate(memories):
            m_norm = normalize(m.content)
            m_terms = set(self._tok.tokenize(m.content))

            coverage = len(q_terms & m_terms) / len(q_terms) if q_terms else 0.0
            substring = _longest_common_substring_ratio(q_norm, m_norm)

            person = 0.0
            name = m.person_name or self.person_names.get(m.person_id or "", "")
            if name and normalize(name) in q_norm:
                person = 1.0

            prior = (n - i) / n if n else 0.0
            score = (
                W_COVERAGE * coverage + W_PERSON * person
                + W_SUBSTRING * substring + W_PRIOR * prior
            )
            m.adjustments.update({
                "rr_coverage": round(coverage, 4), "rr_person": person,
                "rr_substring": round(substring, 4), "rr_prior": round(prior, 4),
            })
            out.append(score)
        return out
