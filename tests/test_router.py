import json

import pytest

from llm_router import LLMError, Router, extract_json, gemini, deepseek, openai, anthropic, ollama
from llm_router import _http


class Fake:
    def __init__(self, name, answer=None, fail=False, vision=True):
        self.name, self.answer, self.fail, self.vision, self.calls = name, answer, fail, vision, 0

    def complete(self, prompt, **kw):
        from llm_router import Reply
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return Reply(self.answer or "ok", self.name, "m", 3, 4)


def test_first_good_answer_wins_and_later_providers_are_not_called():
    a, b = Fake("a", "from a"), Fake("b", "from b")
    assert Router([a, b])("hi") == "from a" and b.calls == 0


def test_falls_back_when_first_fails():
    a, b = Fake("a", fail=True), Fake("b", "from b")
    r = Router([a, b])
    assert r("hi") == "from b" and r.last.provider == "b"


def test_all_fail_raises_with_each_reason():
    with pytest.raises(LLMError) as e:
        Router([Fake("a", fail=True), Fake("b", fail=True)])("hi")
    assert len(e.value.errors) == 2 and "a:" in e.value.errors[0]


def test_text_only_provider_is_skipped_for_pictures():
    a, b = Fake("a", vision=False), Fake("b", "saw it")
    assert Router([a, b])("what is this", images=[b"x"]) == "saw it" and a.calls == 0


def test_plain_callable_is_a_provider_and_usage_is_estimated():
    r = Router([lambda prompt, **kw: "x" * 40])
    r("y" * 80)
    assert r.last.estimated and r.last.tokens_in == 20 and r.last.tokens_out == 10


def test_callbacks_fire():
    seen, errs = [], []
    r = Router([Fake("a", fail=True), Fake("b", "x")], on_reply=seen.append, on_error=lambda n, m: errs.append(n))
    r("hi")
    assert [s.provider for s in seen] == ["b"] and errs == ["a"]


def test_extract_json_handles_fences_and_chatter():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here it is: [1, 2, 3] hope that helps') == [1, 2, 3]
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_no_providers_is_an_error():
    with pytest.raises(ValueError):
        Router([])


# ---- the real providers, with the network replaced
def _patch(monkeypatch, responses):
    sent = []

    def fake(url, headers, body, timeout=60):
        sent.append((url, headers, body))
        return responses.pop(0)
    monkeypatch.setattr(_http, "post_json", fake)
    return sent


def test_gemini_request_shape_and_model_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    sent = _patch(monkeypatch, [(429, {}), (200, {"candidates": [{"content": {"parts": [{"text": " hello "}]}}], "usageMetadata": {"promptTokenCount": 5, "totalTokenCount": 9}})])
    r = gemini(["m1", "m2"]).complete("hi", system="be brief", images=[(b"abc", "image/png")], json=True)
    assert r.text == "hello" and r.model == "m2" and (r.tokens_in, r.tokens_out) == (5, 4)
    url, headers, body = sent[1]
    assert "m2:generateContent" in url and headers["x-goog-api-key"] == "k"
    assert body["system_instruction"]["parts"][0]["text"] == "be brief" and body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["contents"][0]["parts"][1]["inline_data"]["mime_type"] == "image/png"


def test_deepseek_wraps_and_unwraps_json(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    sent = _patch(monkeypatch, [(200, {"choices": [{"message": {"content": json.dumps({"result": [1, 2]})}}], "usage": {"prompt_tokens": 7, "completion_tokens": 2}})])
    r = deepseek().complete("list", json=True)
    assert json.loads(r.text) == [1, 2] and r.tokens_in == 7
    assert "result" in sent[0][2]["messages"][0]["content"] and sent[0][1]["Authorization"] == "Bearer k"


def test_openai_sends_pictures_as_data_urls(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    sent = _patch(monkeypatch, [(200, {"choices": [{"message": {"content": "a cat"}}]})])
    assert openai().complete("what?", images=[(b"abc", "image/jpeg")]).text == "a cat"
    assert sent[0][2]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_anthropic_request_shape(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    sent = _patch(monkeypatch, [(200, {"content": [{"type": "text", "text": "hi there"}], "usage": {"input_tokens": 3, "output_tokens": 2}})])
    r = anthropic("some-model").complete("hello", system="sys", json=True)
    assert r.text == "hi there" and sent[0][1]["x-api-key"] == "k" and "JSON" in sent[0][2]["system"]


def test_missing_key_is_a_clear_error_and_never_leaks(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        gemini().complete("hi")


def test_ollama_needs_no_key(monkeypatch):
    sent = _patch(monkeypatch, [(200, {"choices": [{"message": {"content": "local"}}]})])
    assert ollama().complete("hi").text == "local" and "Authorization" not in sent[0][1]


def test_bad_key_does_not_retry(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    sent = _patch(monkeypatch, [(401, {}), (200, {})])
    with pytest.raises(RuntimeError):
        deepseek().complete("hi")
    assert len(sent) == 1


def test_media_resolution_is_sent(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    sent = _patch(monkeypatch, [(200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})])
    from llm_router import Gemini
    Gemini(["m"], media_resolution="MEDIA_RESOLUTION_LOW").complete("hi", images=[(b"x", "image/jpeg")])
    assert sent[0][2]["generationConfig"]["mediaResolution"] == "MEDIA_RESOLUTION_LOW"


def test_gemini_safety_refusal_is_blocked_not_retried_elsewhere(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    from llm_router import Blocked, Gemini
    sent = _patch(monkeypatch, [(200, {"candidates": [{"finishReason": "SAFETY"}]}), (200, {"candidates": [{"content": {"parts": [{"text": "x"}]}}]})])
    with pytest.raises(Blocked):
        Gemini(["a", "b"]).complete("hi")
    assert len(sent) == 1                                   # the second model was not asked
    ok = Fake("b", "from b")
    with pytest.raises(Blocked):                           # and the Router does not hide it behind a backup provider
        _patch(monkeypatch, [(200, {"promptFeedback": {"blockReason": "SAFETY"}})])
        Router([Gemini(["a"]), ok])("hi")
    assert ok.calls == 0
