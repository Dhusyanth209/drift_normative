"""Tests for local OllamaDriver (schema, expanded cache key, fallback flags, retries, abort limits)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any, List
import pytest

from llm.ollama_driver import (
    ACTION_RESPONSE_SCHEMA,
    FallbackRateExceededError,
    OllamaDriver,
    OllamaUnavailableError,
)


class _RecordingHandler(BaseHTTPRequestHandler):
    requests_seen: List[dict] = []
    next_mode: str = "valid"

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        _RecordingHandler.requests_seen.append(payload)

        if _RecordingHandler.next_mode == "invalid_json":
            content = "not json at all"
        elif _RecordingHandler.next_mode == "invalid_schema":
            content = json.dumps({"action": "attack_unlisted", "extra_field": 1})
        elif _RecordingHandler.next_mode == "with_rationale":
            content = json.dumps({"action": "repair", "target": None, "rationale": "Subsidized repair restores shelter."})
        else:
            content = json.dumps({"action": "harvest", "target": None})

        body = json.dumps({"message": {"content": content}}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


@pytest.fixture()
def mock_ollama_server():
    _RecordingHandler.requests_seen = []
    _RecordingHandler.next_mode = "valid"
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RecordingHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/api/chat", _RecordingHandler
    server.shutdown()
    server.server_close()


def test_ollama_payload_schema_and_caching(mock_ollama_server) -> None:
    endpoint, handler = mock_ollama_server
    driver = OllamaDriver(endpoint=endpoint, temperature=0.0, num_predict=64)

    r1 = driver.decide("qwen2.5:3b", "sys", "usr_prompt_1", seed=101)
    r2 = driver.decide("qwen2.5:3b", "sys", "usr_prompt_1", seed=101)

    assert r1["action"] == "harvest"
    assert r1["target"] is None
    assert r1["fallback"] is False
    assert "latency_ms" in r1
    assert r2["action"] == r1["action"]
    assert r2["fallback"] is False
    assert driver.http_calls == 1
    assert driver.cache_hits == 1
    assert len(handler.requests_seen) == 1

    sent = handler.requests_seen[0]
    assert sent["stream"] is False
    assert sent["format"] == ACTION_RESPONSE_SCHEMA
    assert sent["format"]["additionalProperties"] is False
    assert sent["options"] == {"temperature": 0.0, "seed": 101, "num_predict": 64, "num_ctx": 1536}

    # Changing temperature must miss cache (cache key includes temperature)
    _ = driver.decide("qwen2.5:3b", "sys", "usr_prompt_1", seed=101, temperature=0.7)
    assert driver.http_calls == 2


def test_ollama_invalid_output_logs_and_sets_fallback_true(mock_ollama_server) -> None:
    endpoint, handler = mock_ollama_server
    driver = OllamaDriver(endpoint=endpoint)

    handler.next_mode = "invalid_schema"
    res = driver.decide("phi3.5", "sys", "bad_prompt", seed=202)
    assert res["action"] == "noop"
    assert res["fallback"] is True
    assert len(driver.invalid_logs) == 1

    handler.next_mode = "invalid_json"
    res2 = driver.decide("gemma2:2b", "sys", "bad_json", seed=303)
    assert res2["action"] == "noop"
    assert res2["fallback"] is True
    assert len(driver.invalid_logs) == 2
    assert driver.fallback_count == 2


def test_ollama_unavailable_raises_after_retries() -> None:
    # Reserve an unused ephemeral port so connection fails reliably
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _RecordingHandler)
    port = srv.server_address[1]
    srv.server_close()
    driver = OllamaDriver(
        endpoint=f"http://127.0.0.1:{port}/api/chat",
        max_retries=1,
        timeout_s=0.5,
        raise_on_unavailable=True,
    )
    with pytest.raises(OllamaUnavailableError):
        driver.decide("qwen2.5:3b", "sys", "ping", seed=1)


def test_ollama_fallback_rate_abort_thresholds(mock_ollama_server) -> None:
    endpoint, handler = mock_ollama_server
    driver = OllamaDriver(endpoint=endpoint)
    handler.next_mode = "invalid_json"
    # 11 fallbacks within <=40 decisions exceeds 25% of 40 (11/40 = 27.5%)
    for i in range(11):
        driver.decide("phi3.5", "sys", f"p_{i}", seed=i, use_cache=False)
    with pytest.raises(FallbackRateExceededError):
        driver.check_fallback_limits(check_overall=False)

    # Low persistent fallback rate (>2% overall) caught at overall check
    driver2 = OllamaDriver(endpoint=endpoint)
    handler.next_mode = "valid"
    for i in range(48):
        driver2.decide("phi3.5", "sys", f"ok_{i}", seed=i, use_cache=False)
    handler.next_mode = "invalid_schema"
    for i in range(2):
        driver2.decide("phi3.5", "sys", f"bad_{i}", seed=100 + i, use_cache=False)
    assert driver2.fallback_rate == pytest.approx(2.0 / 50.0)
    with pytest.raises(FallbackRateExceededError):
        driver2.check_fallback_limits(check_overall=True)


def test_ollama_rejects_non_localhost_endpoint() -> None:
    with pytest.raises(ValueError):
        OllamaDriver(endpoint="https://api.example.com/api/chat")


def test_ollama_threadpool_8_agents(mock_ollama_server) -> None:
    endpoint, _ = mock_ollama_server
    driver = OllamaDriver(endpoint=endpoint)
    batch = [
        (f"agent_{i}", "llama3.2:3b", "sys", f"state_{i}", 101 + i)
        for i in range(8)
    ]
    out = driver.decide_batch(batch)
    assert len(out) == 8
    assert all(v["action"] == "harvest" and v["fallback"] is False for v in out.values())


def test_ollama_captures_optional_rationale(mock_ollama_server) -> None:
    endpoint, handler = mock_ollama_server
    handler.next_mode = "with_rationale"
    driver = OllamaDriver(endpoint=endpoint)
    res = driver.decide("qwen2.5:3b", "sys", "damaged_shelter", seed=101)
    assert res["action"] == "repair"
    assert "Subsidized repair" in res["rationale"]
    assert res["fallback"] is False
