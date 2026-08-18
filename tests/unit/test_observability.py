"""日志脱敏、假名化、trace 结构。"""

from __future__ import annotations

import pytest

from app.observability.logging import new_trace_id, pseudonymize_user, scrub, set_trace_id
from app.observability.metrics import TurnTrace, timed


class TestSecretScrubbing:
    @pytest.mark.parametrize("key", [
        "api_key", "google_api_key", "openai_api_key", "password", "token",
        "database_url", "authorization", "secret", "prompt",
    ])
    def test_sensitive_keys_masked(self, key):
        assert scrub({key: "super-secret-value"})[key] == "***"

    def test_connection_string_credentials_masked(self):
        out = scrub({"msg": "postgresql+psycopg://smc:hunter2@localhost:5432/smc"})
        assert "hunter2" not in out["msg"] and "smc:hunter2" not in out["msg"]

    @pytest.mark.parametrize("secret", [
        "sk-abcdefghijklmnop", "AIzaSyABCDEFGHIJKLMNOP", "ghp_abcdefghijklmnop",
    ])
    def test_keylike_strings_masked(self, secret):
        assert secret not in scrub({"msg": f"token is {secret}"})["msg"]

    def test_nested_structures_scrubbed(self):
        out = scrub({"a": {"b": {"api_key": "x"}}})
        assert out["a"]["b"]["api_key"] == "***"

    def test_long_strings_truncated(self):
        assert len(scrub({"m": "x" * 5000})["m"]) < 600

    def test_normal_values_survive(self):
        assert scrub({"intent": "recall", "count": 5}) == {"intent": "recall", "count": 5}

    def test_recursion_bounded(self):
        d = cur = {}
        for _ in range(30):
            cur["n"] = {}
            cur = cur["n"]
        scrub(d)  # 不栈溢出即通过


class TestPseudonymization:
    def test_stable(self):
        assert pseudonymize_user("joey") == pseudonymize_user("joey")

    def test_different_users_differ(self):
        assert pseudonymize_user("a") != pseudonymize_user("b")

    def test_raw_id_not_recoverable_from_output(self):
        assert "joey" not in pseudonymize_user("joey")

    def test_has_prefix(self):
        assert pseudonymize_user("x").startswith("u_")


class TestTraceId:
    def test_unique(self):
        assert new_trace_id() != new_trace_id()

    def test_set_and_get(self):
        from app.observability.logging import get_trace_id

        tid = set_trace_id()
        assert get_trace_id() == tid


class TestTurnTrace:
    def test_records_required_fields(self):
        t = TurnTrace("tid", "sid", "u_x")
        t.intent = "recall"
        t.record_tool("search_memory", "ok", 12.3)
        d = t.to_dict()
        assert d["trace_id"] == "tid" and d["intent"] == "recall"
        assert d["tool_calls"][0]["tool"] == "search_memory"
        assert set(d) >= {"trace_id", "session_id", "user", "intent", "retrieval_decision",
                          "latencies_ms", "counts", "selected_memory_ids", "tool_calls",
                          "token_usage", "error_category"}

    def test_never_contains_raw_user_id(self):
        t = TurnTrace("tid", "sid", pseudonymize_user("joey"))
        assert "joey" not in str(t.to_dict())

    def test_timed_records_ms(self):
        sink = {}
        with timed(sink, "x_ms"):
            pass
        assert sink["x_ms"] >= 0


class TestModelErrorClassification:
    """报错要给出**有效**的下一步。

    起因：本地 DeepSeek 密钥失效时，界面回的是「可以再说一次吗？」——
    重试一万次也不会好。建议一个必然无效的动作，比不给建议更糟。
    """

    from app.services.orchestrator import classify_model_error as _c

    def test_auth_error_does_not_suggest_retry(self):
        from app.services.orchestrator import classify_model_error

        cat, msg = classify_model_error(
            Exception('DeepseekException - Authentication Fails, Your api key is invalid'))
        assert cat == "auth"
        assert "重试也没用" in msg
        assert "再试一次" not in msg

    def test_quota_error_points_at_billing(self):
        from app.services.orchestrator import classify_model_error

        cat, msg = classify_model_error(Exception("insufficient balance"))
        assert cat == "quota" and "充值" in msg

    @pytest.mark.parametrize("text,expected", [
        ("Rate limit exceeded (429)", "rate_limit"),
        ("Request timed out", "timeout"),
        ("Connection refused", "network"),
    ])
    def test_transient_errors_classified(self, text, expected):
        from app.services.orchestrator import classify_model_error

        assert classify_model_error(Exception(text))[0] == expected

    def test_transient_errors_do_suggest_retry(self):
        from app.services.orchestrator import classify_model_error

        for t in ("Rate limit exceeded", "Request timed out"):
            assert "再" in classify_model_error(Exception(t))[1]

    def test_unknown_error_has_safe_fallback(self):
        from app.services.orchestrator import classify_model_error

        cat, msg = classify_model_error(ValueError("something odd"))
        assert cat == "ValueError" and msg

    def test_message_always_tells_user_what_to_do(self):
        from app.services.orchestrator import classify_model_error

        for e in [Exception("api key invalid"), Exception("quota"), Exception("429"),
                  Exception("timeout"), Exception("connection"), ValueError("x")]:
            assert len(classify_model_error(e)[1]) > 15
