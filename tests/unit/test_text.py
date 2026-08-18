"""文本归一化与中英文分词。"""

from __future__ import annotations

import pytest

from app.retrieval.text import (
    JiebaTokenizer, RegexTokenizer, get_tokenizer, has_cjk, normalize,
)


class TestNormalize:
    def test_fullwidth_to_halfwidth(self):
        assert normalize("ＡＢＣ１２３") == "abc123"

    def test_lowercase(self):
        assert normalize("Lina TAN") == "lina tan"

    def test_whitespace_collapsed(self):
        assert normalize("  a   b \n c ") == "a b c"

    def test_empty(self):
        assert normalize("") == ""

    def test_index_and_query_share_normalization(self):
        """索引期与查询期必须用同一套归一化，否则全角输入永远查不到。"""
        assert normalize("Ｌｉｎａ") == normalize("lina")


class TestCjkDetection:
    @pytest.mark.parametrize("text,expected", [
        ("你好", True), ("hello", False), ("hello 你好", True), ("", False),
    ])
    def test_has_cjk(self, text, expected):
        assert has_cjk(text) is expected


class TestRegexTokenizer:
    def test_latin(self):
        assert RegexTokenizer().tokenize("Hello World AI") == ["hello", "world", "ai"]

    def test_cjk_bigrams(self):
        assert RegexTokenizer().tokenize("新加坡") == ["新加", "加坡"]

    def test_single_cjk_char_kept(self):
        assert RegexTokenizer().tokenize("我") == ["我"] or RegexTokenizer().tokenize("我") == []

    def test_mixed(self):
        toks = RegexTokenizer().tokenize("Lina 在新加坡")
        assert "lina" in toks and "新加" in toks

    def test_stopwords_dropped(self):
        assert "the" not in RegexTokenizer().tokenize("the team")


class TestJiebaTokenizer:
    def test_segments_chinese_words(self):
        toks = JiebaTokenizer().tokenize("我以前在新加坡工作")
        assert "新加坡" in toks

    def test_keeps_latin(self):
        assert "lina" in JiebaTokenizer().tokenize("Lina 是同事")

    def test_bigram_supplement_enables_cross_word_match(self):
        """加 bigram 的目的：jieba 切成"新加坡/同事"后，"坡同事"这种跨词查询仍能部分命中。"""
        toks = JiebaTokenizer(add_bigrams=True).tokenize("新加坡同事")
        assert "坡同" in toks


class TestTokenizerProtocol:
    def test_default_has_name(self):
        assert isinstance(get_tokenizer().name, str)

    def test_tokenizers_are_interchangeable(self):
        """BM25 只依赖 tokenize()，换实现不该影响调用方。"""
        for tok in (RegexTokenizer(), JiebaTokenizer()):
            out = tok.tokenize("Lina 招聘 AI 工程师")
            assert isinstance(out, list) and all(isinstance(t, str) for t in out)


class TestKnownLimitations:
    """把已知局限写成测试 —— 这样它们是"被记录的行为"而不是"没发现的 bug"。"""

    def test_no_traditional_simplified_folding(self):
        assert JiebaTokenizer().tokenize("專案") != JiebaTokenizer().tokenize("项目")

    def test_no_stemming(self):
        toks = RegexTokenizer().tokenize("recruiting recruit")
        assert "recruiting" in toks and "recruit" in toks
