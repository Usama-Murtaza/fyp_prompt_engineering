"""Tests for src/ollama_client.py using a FAKE Ollama server (no GPU, no network needed)."""
import requests

from src.ollama_client import OllamaClient, ns_to_s

CONFIG = {
    "ollama_url": "http://localhost:11434",
    "generation": {"num_ctx": 4096},
    "request": {"timeout_seconds": 5, "max_retries": 3, "backoff_seconds": [5, 15, 45], "keep_alive": "30m"},
}
MODEL = "llama3.2:3b-instruct-q4_K_M"
GOOD = {"model": MODEL, "response": "Answer: B", "done": True, "done_reason": "stop",
        "prompt_eval_count": 120, "eval_count": 4, "total_duration": 2_500_000_000,
        "load_duration": 500_000_000, "prompt_eval_duration": 300_000_000, "eval_duration": 1_000_000_000}


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class FakeSession:
    """Plays back a scripted list of responses or exceptions, and remembers what was sent."""
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def post(self, url, json, timeout):
        self.calls.append(json)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return FakeResponse(*step)


def make(script):
    waits = []
    session = FakeSession(script)
    return OllamaClient(CONFIG, session=session, sleep=waits.append), session, waits


def test_ns_to_s():
    assert ns_to_s(2_500_000_000) == 2.5 and ns_to_s(None) is None


def test_success_parses_metadata_and_sends_exact_settings():
    client, session, waits = make([(200, GOOD)])
    r = client.generate("PROMPT", MODEL, 0.8, 202, 512)
    assert r.ok and r.error_status == "ok" and r.attempts == 1 and waits == []
    assert (r.prompt_tokens, r.generated_tokens, r.total_duration_s, r.eval_duration_s) == (120, 4, 2.5, 1.0)
    sent = session.calls[0]
    assert sent["raw"] is True and sent["stream"] is False and sent["prompt"] == "PROMPT"
    assert sent["options"] == {"temperature": 0.8, "seed": 202, "num_ctx": 4096, "num_predict": 512}
    assert "top_p" not in sent["options"]


def test_retries_after_timeout_then_succeeds():
    client, _, waits = make([requests.Timeout(), (200, GOOD)])
    r = client.generate("P", MODEL, 0.0, 101, 256)
    assert r.ok and r.attempts == 2 and waits == [5]


def test_gives_up_after_max_retries_and_records_error():
    client, session, waits = make([requests.Timeout()] * 4)
    r = client.generate("P", MODEL, 0.0, 101, 256)
    assert not r.ok and r.error_status == "timeout" and r.attempts == 4 and waits == [5, 15, 45]


def test_server_error_is_retried_but_client_error_is_not():
    client, _, waits = make([(500, {}), (200, GOOD)])
    assert client.generate("P", MODEL, 0.0, 101, 256).ok and waits == [5]
    client, session, waits = make([(404, {"error": "model not found"})])
    r = client.generate("P", MODEL, 0.0, 101, 256)
    assert not r.ok and r.error_status == "http_404" and r.attempts == 1 and waits == []


def test_wrong_model_in_response_is_flagged():
    client, _, _ = make([(200, dict(GOOD, model="some-other-model"))])
    r = client.generate("P", MODEL, 0.0, 101, 256)
    assert not r.ok and r.error_status == "model_mismatch"


def test_cut_off_answer_is_recorded_not_hidden():
    client, _, _ = make([(200, dict(GOOD, done_reason="length", eval_count=512))])
    r = client.generate("P", MODEL, 0.0, 101, 512)
    assert r.ok and r.done_reason == "length" and r.generated_tokens == 512


def test_broken_json_and_incomplete_response():
    client, _, _ = make([(200, ValueError("bad"))])
    assert client.generate("P", MODEL, 0.0, 101, 256).error_status == "bad_json"
    client, _, _ = make([(200, dict(GOOD, done=False))])
    assert client.generate("P", MODEL, 0.0, 101, 256).error_status == "incomplete_response"
