"""Claude, OpenAI, xAI and Gemini calls against a local fake server: checks what we send and how we read the reply.

No real API is called and no key is needed. The fake server answers in each API's documented response shape.
"""
import json
import os
import threading
import sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

os.environ.setdefault("LLMLAB_OFFLINE", "1")

from llmlab import presets, providers, tokens  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]

SEEN = []


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        SEEN.append(("GET", self.path, None, {k.lower(): v for k, v in self.headers.items()}))
        if "x-goog-api-key" in SEEN[-1][3]:           # Gemini (its SDK sends the key in this header)
            return self._send(200, {"models": [{"name": "models/fake-flash", "inputTokenLimit": 1048576,
                                                "outputTokenLimit": 65536,
                                                "supportedActions": ["generateContent"],
                                                "supportedGenerationMethods": ["generateContent"]}]})
        if self.path.endswith("/models"):
            return self._send(200, {"object": "list", "data": [{"id": "fake-small", "object": "model",
                                                                "created": 0, "owned_by": "x"}]})
        self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        SEEN.append(("POST", self.path, body, {k.lower(): v for k, v in self.headers.items()}))
        if self.path.endswith("/embeddings"):
            from llmlab import search
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            return self._send(200, {"object": "list", "model": body["model"],
                                    "data": [{"object": "embedding", "index": i, "embedding": search.fingerprint(t)}
                                             for i, t in enumerate(texts)],
                                    "usage": {"prompt_tokens": 10, "total_tokens": 10}})
        if self.path.endswith("/chat/completions"):
            if body["model"] == "missing-model":
                return self._send(404, {"error": {"message": "The model does not exist", "type": "invalid_request_error",
                                                  "code": "model_not_found"}})
            if "temperature" in body and body["model"].startswith("reasoner"):
                return self._send(400, {"error": {"message": "Unsupported parameter: 'temperature' is not supported "
                                                             "with this model.", "type": "invalid_request_error",
                                                  "param": "temperature", "code": "unsupported_parameter"}})
            text = '{"intent": "billing", "urgency": "medium", "amount": 1200, "reply": "ok"}' \
                if "response_format" in body else "Duplicate charges are reversed within 5 working days."
            if '"correct"' in json.dumps(body.get("response_format", {})):          # the AI grader
                text = '{"reason": "States 5 working days, as the article says.", "correct": true}'
            return self._send(200, {
                "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 321, "completion_tokens": 140, "total_tokens": 461,
                          "completion_tokens_details": {"reasoning_tokens": 120},
                          "prompt_tokens_details": {"cached_tokens": 256}}})
        if self.path.endswith("/v1/messages"):              # Claude
            return self._send(200, {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                                    "content": [{"type": "text", "text": "Reversed within 5 working days."}],
                                    "stop_reason": "end_turn", "stop_sequence": None,
                                    "usage": {"input_tokens": 40, "output_tokens": 12,
                                              "cache_read_input_tokens": 2000, "cache_creation_input_tokens": 0}})
        if self.path.endswith("/tokenize-text"):
            return self._send(200, {"token_ids": [{"token_id": i, "string_token": "t", "token_bytes": [116]}
                                                  for i in range(17)]})
        if self.path.endswith(":countTokens"):
            return self._send(200, {"totalTokens": 23})
        if self.path.endswith(":generateContent"):
            schema = body.get("generationConfig", {}).get("responseJsonSchema")
            text = '{"intent": "billing", "urgency": "medium", "amount": 1200, "reply": "ok"}' if schema \
                else "Duplicate charges are reversed within 5 working days."
            return self._send(200, {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]},
                                                    "finishReason": "STOP"}],
                                    "usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 20,
                                                      "thoughtsTokenCount": 90, "totalTokenCount": 410}})
        self._send(404, {"error": {"message": "not found"}})


@pytest.fixture(scope="module")
def fake(monkeypatch_module):
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    monkeypatch_module.setenv("OPENAI_BASE_URL", url + "/v1")
    monkeypatch_module.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch_module.setattr(providers, "XAI_BASE_URL", url + "/xai/v1")
    from google import genai
    real = genai.Client

    def client(**kw):
        return real(**kw, http_options={"base_url": url})
    monkeypatch_module.setattr(genai, "Client", client)
    yield url
    srv.shutdown()


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


SESSION = {"openai": "sk-test", "gemini": "g-test", "xai": "x-test", "anthropic": "a-test"}
DOC = presets.parse_docs(presets.docs_text("duplicate-payments"))


def _last(path_part):
    return next(s for s in reversed(SEEN) if path_part in s[1])


def test_openai_request_and_reply(fake):
    req = providers.Request(user=presets.ASHA, system=presets.POWERCO_SYSTEM, documents=DOC, effort="high",
                            examples=[("hi", "hello")])
    r = providers.run("gpt-small", req, SESSION)
    assert r.provider == "openai" and r.tokens_exact and r.input_tokens == 321 and r.output_tokens == 140
    assert "5 working days" in r.text and r.cost_usd > 0
    assert any("120 of the 140 output tokens were thinking" in n for n in r.notes)
    _, _, body, headers = _last("/v1/chat/completions")
    assert headers["authorization"] == "Bearer sk-test"
    assert body["messages"][0] == {"role": "system", "content": presets.POWERCO_SYSTEM}
    assert body["messages"][1:3] == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert '<document id="duplicate-payments">' in body["messages"][-1]["content"]
    assert body["reasoning_effort"] == "high" and body["max_completion_tokens"] == 1500


def test_openai_rejected_temperature_is_dropped_and_noted(fake):
    r = providers.run("gpt-small", providers.Request(user="hi", temperature=0.9), SESSION | {"ids": {"gpt-small": "reasoner-1"}})
    assert r.provider == "openai"
    assert any("rejected `temperature`" in n for n in r.notes)


def test_openai_structured_output(fake):
    r = providers.run("gpt-large", providers.Request(user=presets.ASHA, schema=json.loads(presets.TRIAGE_SCHEMA)),
                      SESSION)
    assert r.data["amount"] == 1200
    body = _last("/v1/chat/completions")[2]
    assert body["response_format"]["type"] == "json_schema" and body["response_format"]["json_schema"]["strict"]


def test_unknown_model_id_falls_back_with_a_hint(fake):
    r = providers.run("gpt-small", providers.Request(user="hi"), SESSION | {"ids": {"gpt-small": "missing-model"}})
    assert r.provider == "offline"
    assert any("wasn't found for your key" in n for n in r.notes)


def test_xai_uses_its_own_base_url_and_key(fake):
    r = providers.run("grok", providers.Request(user=presets.ASHA, temperature=0.3), SESSION)
    assert r.provider == "xai"
    path, body, headers = _last("/xai/v1/chat/completions")[1:]
    assert headers["authorization"] == "Bearer x-test" and body["temperature"] == 0.3 and body["model"] == "grok-4.7"


def test_gemini_request_and_reply(fake):
    req = providers.Request(user=presets.ASHA, system=presets.POWERCO_SYSTEM, documents=DOC, temperature=0.2,
                            effort="low", schema=json.loads(presets.TRIAGE_SCHEMA), examples=[("hi", "hello")])
    r = providers.run("gemini-flash", req, SESSION)
    assert r.provider == "gemini" and r.input_tokens == 300 and r.output_tokens == 110
    assert r.data["intent"] == "billing"
    assert any("90 of the 110 output tokens were thinking" in n for n in r.notes)
    path, body, headers = _last(":generateContent")[1:]
    assert "gemini-3.1-flash-lite" in path and headers["x-goog-api-key"] == "g-test"
    cfg = body["generationConfig"]
    assert cfg["temperature"] == 0.2 and cfg["responseMimeType"] == "application/json"
    tc = cfg["thinkingConfig"]
    assert (tc.get("thinkingLevel") or tc.get("thinking_level")) == "LOW"
    assert body["systemInstruction"]["parts"][0]["text"] == presets.POWERCO_SYSTEM
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]


def test_exact_counts_and_model_lists(fake):
    assert tokens.exact_count("hello there", "gemini-flash", SESSION) == 23
    assert tokens.exact_count("hello there", "grok", SESSION) == 17
    assert tokens.exact_count("hello there", "gemini-pro", {}) is None          # no key: no count
    assert providers.list_models("openai", SESSION)[0]["id"] == "fake-small"
    g = providers.list_models("gemini", SESSION)[0]
    assert g["id"] == "fake-flash" and g["input_limit"] == 1048576


def test_no_key_means_offline_demo():
    r = providers.run("gemini-pro", providers.Request(user=presets.ASHA), {})
    assert r.provider == "offline" and "no Google Gemini API key" in r.notes[0]


def test_claude_prompt_caching_marks_the_shared_part(fake):
    req = providers.Request(user="When is my bill due?", system=presets.POWERCO_SYSTEM, documents=DOC, cache=True)
    r = providers.run("haiku", req, SESSION)
    assert r.provider == "claude" and r.cached_tokens == 2000 and r.input_tokens == 2040
    card = providers.models.get("haiku")
    assert abs(r.cost_usd - card.price(40, 12, 2000)) < 1e-12 and r.cost_usd < card.price(2040, 12)
    assert any("read from the prompt cache" in n for n in r.notes)
    body = _last("/v1/messages")[2]
    content = body["messages"][-1]["content"]
    assert content[0]["cache_control"] == {"type": "ephemeral"} and "</documents>" in content[0]["text"]
    assert content[1]["text"] == "When is my bill due?" and "cache_control" not in content[1]
    assert "temperature" not in body


def test_openai_cached_tokens_are_priced_as_cached(fake):
    r = providers.run("gpt-small", providers.Request(user=presets.ASHA, cache=True), SESSION)
    card = providers.models.get("gpt-small")
    assert r.cached_tokens == 256 and abs(r.cost_usd - card.price(321 - 256, 140, 256)) < 1e-12


def test_ai_grader_uses_the_model_with_a_schema(fake):
    from llmlab import evals, judge
    item = next(g for g in evals.GOLDEN if g["id"] == "duplicate")
    v = judge.judge(item, "Back within five working days [duplicate-payments].", "gpt-small", SESSION)
    assert v["correct"] and v["reason"].startswith("States") and v["judged_by"] != "offline"
    body = _last("/v1/chat/completions")[2]
    assert body["messages"][0]["content"] == judge.JUDGE_SYSTEM and "Required facts: 5 working days" in \
        body["messages"][-1]["content"]


def test_embeddings_search_through_the_api(fake):
    from llmlab import search
    rows, reps = search.recall_table(["keyword", "embeddings: OpenAI", "hybrid: embeddings: OpenAI"], k=3,
                                     session=SESSION)
    assert set(reps) == {"keyword", "embeddings: OpenAI", "hybrid: embeddings: OpenAI"}
    assert _last("/embeddings")[2]["model"] == search.EMBED_MODELS["openai"]
    assert "embeddings: OpenAI" in search.available(SESSION)


def test_record_then_replay_without_a_key(fake, tmp_path, monkeypatch):
    from llmlab import recorded
    monkeypatch.setattr(recorded, "DIR", tmp_path)
    recorded._LOADED.clear()
    monkeypatch.setenv("LLMLAB_RECORD", "1")
    req = providers.Request(user="When is my bill due?", system=presets.POWERCO_SYSTEM)
    real = providers.run("gpt-small", req, SESSION)
    assert (tmp_path / "gpt-small.jsonl").exists() and recorded.count() == {"gpt-small": 1}
    monkeypatch.delenv("LLMLAB_RECORD")
    recorded._LOADED.clear()
    again = providers.run("gpt-small", req, {})                      # no key now
    assert again.provider.startswith("recorded") and again.text == real.text and "recorded" in again.notes[0]
    other = providers.run("gpt-small", req.copy(user="something else"), {})
    assert other.provider == "offline"
    monkeypatch.setenv("LLMLAB_REPLAY", "0")
    assert providers.run("gpt-small", req, {}).provider == "offline"
    recorded._LOADED.clear()


def test_spending_cap_stops_real_calls(fake, monkeypatch):
    monkeypatch.setitem(providers.SPEND, "usd", 0.0)
    providers.set_budget(0.000001)
    try:
        first = providers.run("gpt-small", providers.Request(user="hi"), SESSION)
        second = providers.run("gpt-small", providers.Request(user="hi"), SESSION)
        assert first.provider != "offline" and second.provider == "offline"
        assert "spending cap" in second.notes[0] and "Spent" in providers.spend_summary()
    finally:
        monkeypatch.delenv("LLMLAB_BUDGET_USD")


def test_validate_lessons_runs_and_writes_a_report(fake, tmp_path, monkeypatch):
    import importlib.util
    from llmlab import recorded
    spec = importlib.util.spec_from_file_location("vl", ROOT_DIR / "tools" / "validate_lessons.py")
    vl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vl)
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(vl, "ROOT", tmp_path)
    monkeypatch.setattr(recorded, "DIR", tmp_path / "rec")
    for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "XAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "o-test")
    monkeypatch.setattr(sys, "argv", ["validate_lessons.py", "--quick", "--budget", "50"])
    monkeypatch.setitem(providers.SPEND, "usd", 0.0)
    try:
        assert vl.main() == 0
    finally:
        for k in ("LLMLAB_RECORD", "LLMLAB_REPLAY", "LLMLAB_BUDGET_USD"):
            os.environ.pop(k, None)
        recorded._LOADED.clear()
    report = (tmp_path / "docs" / "validation_report.md").read_text()
    assert "| Lab | Lesson |" in report and report.count("\n| ") >= 10
    assert (tmp_path / "rec" / "gpt-small.jsonl").exists()
