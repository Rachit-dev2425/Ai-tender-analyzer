import pytest

from modules.llm_service import LLMError, LLMService


def test_missing_api_key_gives_clear_error():
    with pytest.raises(LLMError, match="API key is missing"):
        LLMService(api_key="")


class _Err(Exception):
    def __init__(self, code, msg=""):
        super().__init__(msg)
        self.code = code


@pytest.mark.parametrize(
    "exc,kind,needle",
    [
        (_Err(429, "RESOURCE_EXHAUSTED"), "retry", "rate limit"),
        (_Err(403, "forbidden"), "fatal", "API key was rejected"),
        (_Err(400, "API key not valid"), "fatal", "API key was rejected"),
        (_Err(404), "fatal", "model was not found"),
        (_Err(503), "retry", "unavailable"),
        (Exception("Request timed out"), "retry", "timed out"),
    ],
)
def test_error_classification_is_user_friendly(exc, kind, needle):
    k, msg = LLMService._classify(exc)
    assert k == kind and needle in msg


def test_retries_then_raises_user_message(monkeypatch):
    svc = LLMService(api_key="fake-key")
    monkeypatch.setattr("modules.llm_service.time.sleep", lambda s: None)
    calls = {"n": 0}

    def boom(**kw):
        calls["n"] += 1
        raise _Err(429, "RESOURCE_EXHAUSTED")

    svc._client.models.generate_content = boom
    with pytest.raises(LLMError, match="rate limit"):
        svc.generate("hi")
    assert calls["n"] == LLMService.MAX_RETRIES


def test_invalid_key_fails_fast_without_retry(monkeypatch):
    svc = LLMService(api_key="fake-key")
    calls = {"n": 0}

    def boom(**kw):
        calls["n"] += 1
        raise _Err(403, "bad key")

    svc._client.models.generate_content = boom
    with pytest.raises(LLMError, match="rejected"):
        svc.generate("hi")
    assert calls["n"] == 1


def test_success_returns_text():
    svc = LLMService(api_key="fake-key")

    class R:
        text = " hello "

    svc._client.models.generate_content = lambda **kw: R()
    assert svc.generate("hi") == "hello"
