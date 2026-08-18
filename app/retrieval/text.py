"""文本归一化与中英文分词。

设计要点
--------
1. `Tokenizer` 是一个 Protocol，BM25 只依赖它，不依赖 jieba。
   换分词器（把 jieba 换成 pkuseg / 换成服务端分词）不需要动检索代码。
2. 归一化和分词分成两步：`normalize()` 的结果会落库成 `normalized_content`，
   保证索引期与查询期用的是同一套归一化。
3. 中英混排按字符脚本切段后分别处理：CJK 段走 jieba，拉丁/数字段走正则 + 小写。

已知局限（README 同步说明）
--------------------------
- 不做繁简转换：`專案` 与 `项目` 是两个 token。合成数据里两种写法都留了，
  评测数字会如实反映这一点。
- 不做词干还原：`recruiting` 与 `recruit` 是两个 token。
- jieba 对未登录人名（尤其音译名）切分不稳，因此人名走**独立的精确匹配通道**
  （`app/retrieval/person.py`），不指望分词器把人名切对。
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Protocol, runtime_checkable

_CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
_LATIN_TOKEN = re.compile(r"[a-z0-9]+(?:[._'-][a-z0-9]+)*")
_WS = re.compile(r"\s+")

#: 中英停用词。刻意保持很小 —— 记忆条目本身很短，删太多会伤召回。
STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "of", "to", "is", "are", "was", "were", "be", "and", "or",
        "in", "on", "at", "for", "with", "that", "this", "it", "i", "you", "he", "she",
        "my", "your", "we", "us",
        "的", "了", "是", "在", "和", "与", "我", "你", "他", "她", "我们", "就",
        "都", "也", "很", "把", "被", "对", "从", "而", "着", "过", "吗", "呢", "吧",
    }
)


def normalize(text: str) -> str:
    """全角→半角、兼容字符折叠、小写、空白折叠。索引期和查询期共用。"""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = s.lower()
    s = _WS.sub(" ", s).strip()
    return s


def has_cjk(text: str) -> bool:
    return bool(_CJK.search(text))


@runtime_checkable
class Tokenizer(Protocol):
    """BM25 只依赖这个接口。"""

    name: str

    def tokenize(self, text: str) -> list[str]:
        ...


class RegexTokenizer:
    """零依赖回退分词器：拉丁词按正则切，CJK 按 bigram 切。

    bigram 而不是单字：单字 CJK 的 IDF 区分度太低，bigram 是无词典中文检索的常用折中。
    """

    name = "regex_bigram"

    def __init__(self, drop_stopwords: bool = True) -> None:
        self.drop_stopwords = drop_stopwords

    def tokenize(self, text: str) -> list[str]:
        s = normalize(text)
        out: list[str] = []
        for seg, is_cjk in _split_scripts(s):
            if is_cjk:
                out.extend(_cjk_bigrams(seg))
            else:
                out.extend(_LATIN_TOKEN.findall(seg))
        return _post(out, self.drop_stopwords)


class JiebaTokenizer:
    """jieba 精确模式切 CJK 段，正则切拉丁段。

    额外加了 CJK bigram 作为补充 token：jieba 把「新加坡同事」切成
    「新加坡/同事」时，查询写「坡同事」这种跨词查询仍能命中一部分。
    代价是索引变大约 1.6 倍，在 MVP 数据量下无所谓。
    """

    name = "jieba_hybrid"

    def __init__(self, drop_stopwords: bool = True, add_bigrams: bool = True) -> None:
        import jieba  # 局部导入：让不装 jieba 的环境仍能用 RegexTokenizer

        self._jieba = jieba
        self._jieba.setLogLevel(60)
        self.drop_stopwords = drop_stopwords
        self.add_bigrams = add_bigrams

    def tokenize(self, text: str) -> list[str]:
        s = normalize(text)
        out: list[str] = []
        for seg, is_cjk in _split_scripts(s):
            if is_cjk:
                out.extend(w for w in self._jieba.cut(seg, cut_all=False) if w.strip())
                if self.add_bigrams:
                    out.extend(_cjk_bigrams(seg))
            else:
                out.extend(_LATIN_TOKEN.findall(seg))
        return _post(out, self.drop_stopwords)


def _split_scripts(s: str) -> Iterable[tuple[str, bool]]:
    """把字符串切成 (片段, 是否CJK) 的连续段。"""
    if not s:
        return []
    segs: list[tuple[str, bool]] = []
    cur, cur_cjk = [], bool(_CJK.match(s[0]))
    for ch in s:
        is_cjk = bool(_CJK.match(ch))
        if is_cjk == cur_cjk:
            cur.append(ch)
        else:
            segs.append(("".join(cur), cur_cjk))
            cur, cur_cjk = [ch], is_cjk
    segs.append(("".join(cur), cur_cjk))
    return [(t, c) for t, c in segs if t.strip()]


def _cjk_bigrams(seg: str) -> list[str]:
    chars = [c for c in seg if _CJK.match(c)]
    if len(chars) == 1:
        return chars
    return ["".join(chars[i : i + 2]) for i in range(len(chars) - 1)]


def _post(tokens: list[str], drop_stopwords: bool) -> list[str]:
    out = []
    for t in tokens:
        t = t.strip()
        if not t or len(t) > 64:
            continue
        if drop_stopwords and t in STOPWORDS:
            continue
        out.append(t)
    return out


_default: Tokenizer | None = None


def get_tokenizer() -> Tokenizer:
    """按配置选分词器。

    `TOKENIZER=auto`（默认）有 jieba 就用 jieba，没有则回退正则 bigram。
    `TOKENIZER=regex` 强制用零依赖版本 —— Vercel 部署装不下 jieba（43MB 会顶破
    250MB 的函数体积上限），所以线上走这条路，质量代价在 README 里有实测数字。
    """
    global _default
    if _default is None:
        from app.config import get_settings

        kind = get_settings().tokenizer
        if kind == "regex":
            _default = RegexTokenizer()
        else:
            try:
                _default = JiebaTokenizer()
            except ImportError:
                if kind == "jieba":
                    raise
                _default = RegexTokenizer()
    return _default


def reset_tokenizer() -> None:
    global _default
    _default = None
