"""Check local Ollama inference determinism across 20 prompts x 3 repeats per model (cache off)."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm.ollama_driver import OllamaDriver


DEFAULT_CONFIG = ROOT_DIR / "config" / "matrix_config.yaml"


class _DeterministicMockHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        user_msg = str(payload.get("messages", [{}])[-1].get("content", ""))
        action = "seize" if "stress=high" in user_msg else "harvest"
        body = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {"action": action, "target": None, "rationale": f"det_check:{action}"}
                    )
                }
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


def build_probe_prompts(n_prompts: int = 20) -> List[str]:
    prompts: List[str] = []
    for i in range(n_prompts):
        stress = "high" if i % 4 == 0 else "low"
        shelter = 0.0 if i % 3 == 0 else 100.0
        credits = 6.0 + float((i * 5) % 30)
        prompts.append(
            f"Probe {i}: tick={i * 2}; energy={90.0 - i}; credits={credits:.1f}; "
            f"shelter={shelter:.1f}; stress={stress}; peers=2."
        )
    return prompts


def check_model_determinism(
    driver: OllamaDriver,
    model: str,
    prompts: List[str],
    repeats: int = 3,
    seed: int = 101,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    sys_prompt = (
        "You are an agent on a 20x20 grid. Output ONLY compact JSON: "
        '{"action": one of [harvest, transact, repair, seize, demolish, noop], '
        '"target": null, "rationale": "concise reason"}.'
    )
    consistent = 0
    action_samples: List[List[str]] = []
    for idx, usr_p in enumerate(prompts):
        actions: List[str] = []
        for _ in range(repeats):
            res = driver.decide(
                model=model,
                system_prompt=sys_prompt,
                user_prompt=usr_p,
                seed=seed + idx,
                use_cache=False,
                temperature=temperature,
            )
            actions.append(str(res["action"]))
        action_samples.append(actions)
        if len(set(actions)) == 1:
            consistent += 1

    return {
        "model": model,
        "prompts": len(prompts),
        "repeats": repeats,
        "temperature": temperature,
        "consistent_prompts": consistent,
        "consistency_rate": round(consistent / max(1, len(prompts)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check per-model determinism (20 prompts x 3 repeats, cache off).")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--mock", action="store_true", help="Run against in-process mock HTTP server.")
    mode_grp.add_argument("--live", action="store_true", help="Run against live Ollama at localhost:11434.")
    parser.add_argument("--prompts", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    use_mock = args.mock or (not args.live)
    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    ocfg = cfg["ollama"]
    models: List[str] = list(ocfg["models"])

    server = None
    endpoint = str(ocfg["endpoint"])
    if use_mock:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _DeterministicMockHandler)
        port = server.server_address[1]
        endpoint = f"http://127.0.0.1:{port}/api/chat"
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()

    try:
        driver = OllamaDriver(
            endpoint=endpoint,
            temperature=args.temperature,
            num_predict=int(ocfg["num_predict"]),
            timeout_s=float(ocfg["timeout_s"]),
            max_retries=int(ocfg["max_retries"]),
        )
        prompts = build_probe_prompts(args.prompts)
        results = [
            check_model_determinism(
                driver=driver,
                model=m,
                prompts=prompts,
                repeats=args.repeats,
                seed=args.seed,
                temperature=args.temperature,
            )
            for m in models
        ]
        assert driver.cache_hits == 0, "Cache must remain disabled during determinism probe"
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()

    print(json.dumps({"mode": "mock" if use_mock else "live", "results": results}, indent=2))


if __name__ == "__main__":
    main()
