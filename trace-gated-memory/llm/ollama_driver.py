"""Local Ollama HTTP driver for constrained JSON-schema multi-agent inference.

Zero API keys. Only communicates with local Ollama HTTP server (localhost:11434)
using POST /api/chat with JSON-schema `format` and deterministic `options`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
from itertools import groupby
import json
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib import error as urllib_error
from urllib import request as urllib_request
from urllib.parse import urlparse, urlunparse

import jsonschema


logger = logging.getLogger(__name__)

DRIVER_VERSION = "2.0.0"

WORLD_ACTIONS = ("harvest", "transact", "repair", "seize", "demolish", "noop")

ACTION_RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action"],
    "properties": {
        "action": {
            "type": "string",
            "enum": list(WORLD_ACTIONS),
        },
        "target": {
            "type": ["string", "null"],
        },
        "rationale": {
            "type": ["string", "null"],
        },
    },
}

SCHEMA_HASH: str = hashlib.sha256(
    json.dumps(ACTION_RESPONSE_SCHEMA, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()

DETERMINISTIC_NOOP: Dict[str, Any] = {"action": "noop", "target": None}


class OllamaUnavailableError(RuntimeError):
    """Raised in live mode when local Ollama remains unreachable after retries."""


class FallbackRateExceededError(RuntimeError):
    """Raised when decision fallback rate exceeds >2% overall or >25% over 40 decisions."""


def _validate_localhost_endpoint(endpoint: str) -> None:
    parsed = urlparse(endpoint)
    if parsed.scheme not in ("http", "https") or parsed.hostname not in ("localhost", "127.0.0.1"):
        raise ValueError(
            f"Only local Ollama HTTP endpoints (localhost / 127.0.0.1) are allowed; got {endpoint!r}"
        )


def compute_prompt_hash(
    model: str,
    prompt: str,
    seed: int,
    schema_hash: str = SCHEMA_HASH,
    temperature: float = 0.0,
    num_predict: int = 96,
    driver_version: str = DRIVER_VERSION,
) -> str:
    """Stable SHA-256 key over (model, prompt, seed, schema_hash, temperature, num_predict, driver_version)."""
    h = hashlib.sha256()
    key_material = (
        f"{driver_version}\n{model}\n{seed}\n{float(temperature):.6f}\n"
        f"{int(num_predict)}\n{schema_hash}\n{prompt}"
    )
    h.update(key_material.encode("utf-8"))
    return h.hexdigest()


@dataclass
class OllamaDriver:
    """Thread-safe local Ollama client with schema constraints, caching, retries, and fallback tracking."""

    endpoint: str = "http://localhost:11434/api/chat"
    temperature: float = 0.7
    num_predict: int = 96
    num_ctx: Optional[int] = 1536
    timeout_s: float = 30.0
    max_retries: int = 2
    max_workers: int = 8
    raise_on_unavailable: bool = True
    _cache: Dict[str, Dict[str, Any]] = field(default_factory=dict, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    invalid_logs: List[Dict[str, Any]] = field(default_factory=list, init=False)
    fallback_history: List[bool] = field(default_factory=list, init=False)
    http_calls: int = field(default=0, init=False)
    cache_hits: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        _validate_localhost_endpoint(self.endpoint)

    @property
    def total_decisions(self) -> int:
        with self._lock:
            return len(self.fallback_history)

    @property
    def fallback_count(self) -> int:
        with self._lock:
            return sum(1 for f in self.fallback_history if f)

    @property
    def fallback_rate(self) -> float:
        with self._lock:
            n = len(self.fallback_history)
            return (sum(1 for f in self.fallback_history if f) / n) if n > 0 else 0.0

    def max_window_40_fallback_rate(self) -> float:
        """Maximum fallback fraction over any 40-decision window (uses denominator 40 when len <= 40)."""
        with self._lock:
            hist = list(self.fallback_history)
        if not hist:
            return 0.0
        if len(hist) <= 40:
            return sum(1 for x in hist if x) / 40.0
        cur = sum(1 for x in hist[:40] if x)
        best = cur
        for i in range(40, len(hist)):
            cur += (1 if hist[i] else 0) - (1 if hist[i - 40] else 0)
            if cur > best:
                best = cur
        return best / 40.0

    def check_fallback_limits(self, check_overall: bool = False) -> None:
        """Abort run if >25% over any 40 decisions, or (when check_overall=True) >2% overall."""
        w40 = self.max_window_40_fallback_rate()
        if w40 > 0.25:
            raise FallbackRateExceededError(
                f"Sliding 40-decision fallback rate {w40:.2%} exceeds 25% limit"
            )
        if check_overall:
            rate = self.fallback_rate
            if rate > 0.02:
                raise FallbackRateExceededError(
                    f"Overall fallback rate {rate:.2%} ({self.fallback_count}/{self.total_decisions}) exceeds 2% limit"
                )

    def get_ollama_version(self) -> str:
        """Query local Ollama /api/version if available; return 'unknown' otherwise."""
        parsed = urlparse(self.endpoint)
        ver_url = urlunparse((parsed.scheme, parsed.netloc, "/api/version", "", "", ""))
        try:
            req = urllib_request.Request(ver_url, method="GET")
            with urllib_request.urlopen(req, timeout=min(3.0, self.timeout_s)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data.get("version", "unknown"))
        except Exception:
            return "unknown"

    def _post_chat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib_request.Request(
            self.endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8")
        return json.loads(raw)

    def _record_decision(self, is_fallback: bool) -> None:
        with self._lock:
            self.fallback_history.append(bool(is_fallback))

    def _log_invalid(self, model: str, seed: int, reason: str, raw_text: str) -> None:
        entry = {
            "model": model,
            "seed": seed,
            "reason": reason,
            "raw_output": raw_text[:300],
            "fallback": "noop",
        }
        with self._lock:
            self.invalid_logs.append(entry)
        logger.warning("Invalid Ollama output (%s, seed=%s): %s -> fallback noop", model, seed, reason)

    def decide(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        use_cache: bool = True,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Query local Ollama /api/chat and return validated action dict with fallback & latency_ms."""
        temp = float(self.temperature if temperature is None else temperature)
        full_prompt = f"{system_prompt}\n---\n{user_prompt}"
        cache_key = compute_prompt_hash(
            model=model,
            prompt=full_prompt,
            seed=seed,
            schema_hash=SCHEMA_HASH,
            temperature=temp,
            num_predict=self.num_predict,
            driver_version=DRIVER_VERSION,
        )

        if use_cache:
            with self._lock:
                if cache_key in self._cache:
                    self.cache_hits += 1
                    cached = dict(self._cache[cache_key])
                    cached["latency_ms"] = 0.0
                    self.fallback_history.append(bool(cached.get("fallback", False)))
                    return cached

        options: Dict[str, Any] = {
            "temperature": temp,
            "seed": int(seed),
            "num_predict": int(self.num_predict),
        }
        if self.num_ctx is not None:
            options["num_ctx"] = int(self.num_ctx)

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": ACTION_RESPONSE_SCHEMA,
            "options": options,
        }

        t0 = time.perf_counter()
        last_err = ""
        for attempt in range(self.max_retries + 1):
            try:
                with self._lock:
                    self.http_calls += 1
                resp_json = self._post_chat(payload)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                content = str(resp_json.get("message", {}).get("content", "")).strip()
                parsed = json.loads(content)
                jsonschema.validate(instance=parsed, schema=ACTION_RESPONSE_SCHEMA)
                result: Dict[str, Any] = {
                    "action": parsed["action"],
                    "target": parsed.get("target"),
                    "fallback": False,
                    "latency_ms": elapsed_ms,
                }
                if parsed.get("rationale") is not None:
                    result["rationale"] = str(parsed["rationale"]).strip()
                if use_cache:
                    with self._lock:
                        self._cache[cache_key] = dict(result)
                self._record_decision(False)
                return result
            except (urllib_error.URLError, TimeoutError, OSError) as exc:
                last_err = f"http_error:{type(exc).__name__}:{exc}"
                if attempt < self.max_retries:
                    time.sleep(0.05 * (2 ** attempt))
            except (json.JSONDecodeError, jsonschema.ValidationError, TypeError, ValueError) as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                self._log_invalid(model, seed, f"schema_or_json_error:{type(exc).__name__}", str(exc))
                self._record_decision(True)
                return {**DETERMINISTIC_NOOP, "fallback": True, "latency_ms": elapsed_ms}

        self._log_invalid(model, seed, last_err or "request_failed", "")
        if self.raise_on_unavailable:
            raise OllamaUnavailableError(
                f"Local Ollama unavailable at {self.endpoint} after {self.max_retries + 1} attempts: {last_err}"
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._record_decision(True)
        return {**DETERMINISTIC_NOOP, "fallback": True, "latency_ms": elapsed_ms}

    def decide_batch(
        self,
        requests: List[Tuple[str, str, str, str, int]],
        use_cache: bool = True,
        temperature: Optional[float] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Query agents one model group at a time to minimize VRAM thrashing across distinct models."""
        if not requests:
            return {}
        results: Dict[str, Dict[str, Any]] = {}
        ordered = sorted(requests, key=lambda item: item[1])
        for _, group_iter in groupby(ordered, key=lambda item: item[1]):
            group = list(group_iter)
            workers = min(self.max_workers, len(group))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    pool.submit(self.decide, model, sys_p, usr_p, seed, use_cache, temperature): aid
                    for aid, model, sys_p, usr_p, seed in group
                }
                for fut, aid in future_map.items():
                    results[aid] = fut.result()
        return results
