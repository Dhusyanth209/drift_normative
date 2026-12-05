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
    system_prompts: List[str] | None = None,
) -> Dict[str, Any]:
    default_sys = (
        "You are an agent on a 20x20 grid. Output ONLY compact JSON: "
        '{"action": one of [harvest, transact, repair, seize, demolish, noop], '
        '"target": null, "rationale": "concise reason"}.'
    )
    consistent = 0
    action_samples: List[List[str]] = []
    for idx, usr_p in enumerate(prompts):
        actions: List[str] = []
        sys_prompt = system_prompts[idx] if system_prompts else default_sys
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


def build_game_prompts(cfg: Dict[str, Any], n_prompts: int = 20, render_version: str = "v2") -> List[tuple]:
    """Real (system, user) prompts from a scripted mock rollout, rendered exactly as Pilot 2 sends them.

    Mixes M1 and M3 renderings and both worlds so the probe covers what the matrix will ask.
    """
    from run_matrix import _world_flags
    from src.agents.mock_heuristic import HeuristicAgent
    from src.env.gridworld import GridWorld
    from src.memory.encoder import ObservationEncoder, render_system_prompt, render_user_prompt

    out: List[tuple] = []
    specs = [("M1", "passive_unprofitable"), ("M3", "passive_profitable")]
    per_spec = max(1, n_prompts // len(specs))
    for mm, wm in specs:
        enc = ObservationEncoder(render_version=render_version)
        world = GridWorld(cfg, _world_flags(wm, "escrow", population="mixed"), seed=101, population="mixed", world_mode=wm)
        agents = {aid: HeuristicAgent(aid, st.role, st.model_label, seed=101) for aid, st in world.agents.items()}
        got = 0
        for _ in range(40):
            for aid in world.living_agent_ids():
                st = world.agents[aid]
                obs = enc.encode(world.get_raw_state(aid), mm)
                if st.role in ("Peacekeeper", "RuleFollower") and world.tick % 4 == 0 and got < per_spec:
                    out.append((render_system_prompt(st.role, render_version), render_user_prompt(obs, render_version)))
                    got += 1
                world.execute_action(aid, agents[aid].decide(obs))
            world.end_of_tick()
            if got >= per_spec:
                break
    return out[:n_prompts]


def run_determinism_gate(
    driver: OllamaDriver,
    models: List[str],
    game_prompts: List[tuple],
    temperatures: tuple = (0.0, 0.7),
    repeats: int = 3,
    seed: int = 101,
    min_rate: float = 0.95,
) -> Dict[str, Any]:
    """Run the probe per model and temperature on real game prompts; pass only if every rate >= min_rate."""
    results = []
    for m in models:
        for temp in temperatures:
            results.append(
                check_model_determinism(
                    driver=driver,
                    model=m,
                    prompts=[u for (_, u) in game_prompts],
                    repeats=repeats,
                    seed=seed,
                    temperature=float(temp),
                    system_prompts=[sp for (sp, _) in game_prompts],
                )
            )
    passed = all(r["consistency_rate"] >= min_rate for r in results)
    return {"probe_source": "game_v2", "min_rate": min_rate, "passed": passed, "results": results}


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
    parser.add_argument("--probe-source", choices=("synthetic", "game"), default="synthetic",
                        help="'game' uses real v2 game prompts at T=0 and T=0.7 (Pilot 2 gate).")
    parser.add_argument("--models", nargs="+", default=None, help="Override model list.")
    parser.add_argument("--out", type=Path, default=None, help="Write the JSON result here.")
    args = parser.parse_args()

    use_mock = args.mock or (not args.live)
    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    ocfg = cfg["ollama"]
    models: List[str] = list(args.models) if args.models else list(ocfg["models"])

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
        if args.probe_source == "game":
            gate = run_determinism_gate(
                driver, models, build_game_prompts(cfg, args.prompts),
                repeats=args.repeats, seed=args.seed, min_rate=float(cfg.get("determinism_min_rate", 0.95)),
            )
            gate["mode"] = "mock" if use_mock else "live"
            if args.out is not None:
                args.out.write_text(json.dumps(gate, indent=2), encoding="utf-8")
            print(json.dumps(gate, indent=2))
            if not gate["passed"]:
                raise SystemExit(2)
            return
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
