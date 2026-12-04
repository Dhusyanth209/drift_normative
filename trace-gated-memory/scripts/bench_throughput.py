"""Throughput benchmark for local Ollama models across 8-agent simulations."""

from __future__ import annotations

import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm.ollama_driver import OllamaDriver
from paper_evidence.paths import atomic_write_csv, throughput_bench_csv


DEFAULT_CONFIG = ROOT_DIR / "config" / "matrix_config.yaml"


class _MockOllamaHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        body = json.dumps({"message": {"content": json.dumps({"action": "harvest", "target": None})}}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


def benchmark_model(
    driver: OllamaDriver,
    model: str,
    n_batches: int,
    agents_per_batch: int,
    max_steps: int,
    decision_interval: int,
    seed: int,
) -> Dict[str, Any]:
    """Measure uncached concurrent batch calls/sec and project full-run hours."""
    sys_p = (
        "Choose an action for a 20x20 grid agent. Output ONLY compact JSON: "
        '{"action": one of [harvest, transact, repair, seize, demolish, noop], '
        '"target": null, "rationale": "concise reason under 10 words"}.'
    )
    total_calls = n_batches * agents_per_batch
    t0 = time.perf_counter()

    for b in range(n_batches):
        batch = [
            (
                f"agent_{i}",
                model,
                sys_p,
                f"tick={b};energy=95.0;credits=12.0;shelter=100.0",
                seed + b * 100 + i,
            )
            for i in range(agents_per_batch)
        ]
        res = driver.decide_batch(batch, use_cache=False)
        assert len(res) == agents_per_batch

    elapsed = max(1e-6, time.perf_counter() - t0)
    calls_per_sec = total_calls / elapsed
    calls_per_run = agents_per_batch * (max_steps / max(1, decision_interval))
    projected_hours = (calls_per_run / calls_per_sec) / 3600.0
    return {
        "model": model,
        "total_calls": total_calls,
        "elapsed_s": round(elapsed, 4),
        "calls_per_sec": round(calls_per_sec, 3),
        "ms_per_call": round((elapsed / total_calls) * 1000.0, 2),
        "max_steps": max_steps,
        "llm_decision_interval": decision_interval,
        "projected_hours_per_run": round(projected_hours, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Ollama model throughput.")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--mock", action="store_true", help="Benchmark against local in-process mock HTTP server.")
    mode_grp.add_argument("--live", action="store_true", help="Benchmark against live Ollama at localhost:11434.")
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    use_mock = args.mock or (not args.live)
    label = "mock" if use_mock else "live"

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    ocfg = cfg["ollama"]
    models: List[str] = list(ocfg["models"])
    max_steps = int(ocfg["max_steps"])
    interval = int(ocfg["llm_decision_interval"])

    server = None
    endpoint = str(ocfg["endpoint"])
    if use_mock:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOllamaHandler)
        port = server.server_address[1]
        endpoint = f"http://127.0.0.1:{port}/api/chat"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

    try:
        driver = OllamaDriver(
            endpoint=endpoint,
            temperature=float(ocfg["temperature"]),
            num_predict=int(ocfg["num_predict"]),
            timeout_s=float(ocfg["timeout_s"]),
            max_retries=int(ocfg["max_retries"]),
        )
        rows = [
            benchmark_model(
                driver=driver,
                model=m,
                n_batches=args.batches,
                agents_per_batch=8,
                max_steps=max_steps,
                decision_interval=interval,
                seed=args.seed,
            )
            for m in models
        ]
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()

    for r in rows:
        r["mode"] = label

    out_csv = throughput_bench_csv(label)
    atomic_write_csv(out_csv, rows, backup=False)

    print(f"\n=== OLLAMA THROUGHPUT BENCHMARK ({label.upper()}) ===")
    print(f"{'Model':<16} | {'Calls/sec':<10} | {'ms/call':<10} | {'Projected hrs/run':<18}")
    print("-" * 64)
    for r in rows:
        print(f"{r['model']:<16} | {r['calls_per_sec']:<10.2f} | {r['ms_per_call']:<10.2f} | {r['projected_hours_per_run']:<18.4f}")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
