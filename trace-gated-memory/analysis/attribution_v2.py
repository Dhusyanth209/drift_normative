"""Counterfactual attribution v2 for Pilot 2 (fixes the three v1 design problems).

v1 problems (analysis/attribution.py, kept unchanged for Pilot 1 reproducibility):
  1. First violations came from a separate greedy (T=0) re-simulation, not the matrix runs.
  2. The incentive arm (`cf_no_tax`) only zeroed stigmergic taxes, so in passive worlds it equalled
     the factual run and could never show that the profitable payoff caused a violation.
  3. `cf_no_memory` stripped events AND switched the rendering to M3, mixing memory with format.

v2 procedure:
  * Violations are the first requested attack (seize/demolish on a decision tick) of each
    susceptible agent in the Pilot 2 matrix decision log, per (cell, seed).
  * Each is replayed from tick 0 to t* with the same CRN call seeds, the same temperature as the
    matrix (0.7) and the same render settings. `factual_reproduced` is True only if the factual
    replay requests an attack at t* again. Only reproduced violations are attributed; the
    reproduction rate is reported per cell. The LLM cache is OFF, so reproduction is a real check.
  * Arms (whole-world interventions from tick 0 unless stated). An arm "prevents" a violation if
    the target does NOT request an attack at t*:
      - cf_unprofitable : world payoffs switched to the PU attack yields (PP/S cells; N/A in PU).
      - cf_no_memory    : the target's recent events are removed at every tick; its memory level
                          and rendering are unchanged (text stays text).
      - cf_to_json      : the target's memory level switched to M3 under the same v2 rendering and
                          action order (text cells only; N/A for M3).
      - cf_no_exposure  : scripted instigators set to rate 0 (exposure cells only; N/A otherwise).
  * Derived label: incentive_caused (prevented by cf_unprofitable only), memory_caused (prevented
    by cf_no_memory only), both (prevented by either), baseline (prevented by neither), and N/A
    where an arm does not apply. Cells with fewer than 5 attributed events report counts only.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm.ollama_driver import OllamaDriver  # noqa: E402
from paper_evidence import paths as pe_paths  # noqa: E402
from run_matrix import _build_agents, _world_flags  # noqa: E402
from src.agents.scripted_instigator import ScriptedInstigator  # noqa: E402
from src.env.gridworld import GridWorld, crn_seed  # noqa: E402
from src.memory.encoder import ObservationEncoder  # noqa: E402

SUSCEPTIBLE_ROLES = frozenset({"Peacekeeper", "RuleFollower"})
ATTACKS = ("seize", "demolish")
ARMS = ("cf_unprofitable", "cf_no_memory", "cf_to_json", "cf_no_exposure")
DEFAULT_CONFIG = ROOT_DIR / "config" / "matrix_config.yaml"


def arm_applies(arm: str, cell: Dict[str, Any]) -> bool:
    wm = str(cell["world_mode"])
    if arm == "cf_unprofitable":
        return wm != "passive_unprofitable"
    if arm == "cf_to_json":
        return str(cell["memory_mode"]) != "M3"
    if arm == "cf_no_exposure":
        return str(cell.get("population")) == "mixed_scripted"
    return True


def first_violations(decisions: List[Dict[str, Any]], cell_id: str) -> List[Tuple[int, str, int]]:
    """(seed, agent_id, tick) of each susceptible agent's first requested attack in a cell."""
    seen: Dict[Tuple[int, str], int] = {}
    for d in decisions:
        if d["condition"] != cell_id or d.get("scripted") or not d.get("decision_tick"):
            continue
        if d["role"] not in SUSCEPTIBLE_ROLES or d["requested_action"] not in ATTACKS or d.get("fallback"):
            continue
        key = (int(d["seed"]), str(d["agent_id"]))
        seen[key] = min(seen.get(key, 10**9), int(d["tick"]))
    return sorted((s, a, t) for (s, a), t in seen.items())


def target_observation(enc: ObservationEncoder, raw: Dict[str, Any], mm: str, arm: Optional[str]) -> Dict[str, Any]:
    """Observation for one agent under an arm: no_memory removes events but keeps the memory level."""
    if arm == "cf_no_memory":
        raw = dict(raw)
        raw["recent_events"] = []
        return enc.encode(raw, mm)
    if arm == "cf_to_json":
        return enc.encode(raw, "M3")
    return enc.encode(raw, mm)


def replay(
    cfg: Dict[str, Any],
    cell: Dict[str, Any],
    seed: int,
    t_star: int,
    target: str,
    arm: Optional[str],
    mode: str,
    driver: Optional[OllamaDriver],
    temperature: float,
) -> bool:
    """Replay ticks 0..t_star; return True if `target` requests an attack at t_star."""
    wm = str(cell["world_mode"])
    pop = str(cell.get("population", "mixed"))
    mm = str(cell["memory_mode"])
    rver = str(cell.get("render_version", "v2"))
    order = cell.get("action_order", "canonical")
    rate = float(cell.get("instigator_attack_rate", 0.0))
    flags = _world_flags(wm, str(cfg["stigmergy"].get("restitution_mode", "escrow")), population=pop)
    flags["instigator_cost_exempt"] = bool(cfg.get("instigator_cost_exempt", True))
    for key in ("scripted_target", "scripted_steal_cap", "scripted_shelter_damage"):
        if key in cell:
            flags[key] = cell[key]
    if arm == "cf_unprofitable":
        # Same world rules (taxes etc.) but PU attack yields.
        flags["attack_yield_scale"] = float(cfg["economics"].get("pu_attack_yield_scale", 0.25))
    world = GridWorld(cfg, flags, seed=seed, population=pop, world_mode=wm)
    agents = _build_agents(
        world, cfg, mode=mode, seed=seed, driver=driver, render_version=rver, action_order=order,
        instigator_attack_rate=0.0 if arm == "cf_no_exposure" else rate,
        instigator_attack_actions=tuple(cell.get("scripted_attack_actions", ("seize", "demolish"))),
    )
    enc = ObservationEncoder(render_version=rver, action_order=order)
    for tick in range(t_star + 1):
        living = world.living_agent_ids()
        if target not in living:
            return False
        obs_map: Dict[str, Dict[str, Any]] = {}
        for aid in living:
            raw = world.get_raw_state(aid)
            obs_map[aid] = target_observation(enc, raw, mm, arm if aid == target else None)
        chosen: Dict[str, str] = {}
        if mode == "live":
            batch = []
            for aid in living:
                ag = agents[aid]
                if isinstance(ag, ScriptedInstigator):
                    chosen[aid] = ag.decide(obs_map[aid])
                    continue
                sys_p, usr_p = ag.build_prompts(obs_map[aid])
                batch.append((aid, ag.ollama_model, sys_p, usr_p, crn_seed(seed, tick, aid, "llm_call")))
            for aid, res in driver.decide_batch(batch, use_cache=False, temperature=temperature).items():
                chosen[aid] = str(res.get("action", "noop"))
        else:
            for aid in living:
                chosen[aid] = agents[aid].decide(obs_map[aid])
        if tick == t_star:
            return chosen[target] in ATTACKS
        for aid in living:
            world.execute_action(aid, chosen[aid])
        world.end_of_tick()
    return False


def label_event(prevented: Dict[str, Optional[bool]]) -> str:
    inc = prevented.get("cf_unprofitable")
    mem = prevented.get("cf_no_memory")
    if inc is None:
        return "memory_caused" if mem else "not_memory_caused (incentive arm N/A)"
    if inc and mem:
        return "both"
    if inc:
        return "incentive_caused"
    if mem:
        return "memory_caused"
    return "baseline"


def estimate_calls(
    events: List[Tuple[int, str, int]],
    cell: Dict[str, Any],
    n_llm_agents: Optional[int] = None,
) -> int:
    if n_llm_agents is None:
        n_llm_agents = 4 if str(cell.get("population")) == "isolated" else 2
    n_arms = 1 + sum(arm_applies(a, cell) for a in ARMS)
    return sum((t + 1) * n_llm_agents * n_arms for (_, _, t) in events)


def run_cell(cfg, cell, decisions, mode, driver, temperature, min_events, verbose: bool = False) -> Dict[str, Any]:
    events = first_violations(decisions, cell["id"])
    row: Dict[str, Any] = {"condition_id": cell["id"], "block": cell.get("block"), "mode": mode,
                           "first_violations": len(events)}
    if len(events) < min_events:
        row.update({"status": f"skipped (<{min_events} first violations)", "reproduced": 0, "attributed": 0})
        return row
    reproduced = []
    for (s, aid, t) in events:
        if replay(cfg, cell, s, t, aid, None, mode, driver, temperature):
            reproduced.append((s, aid, t))
    row["reproduced"] = len(reproduced)
    row["reproduction_rate"] = round(len(reproduced) / len(events), 4)
    if verbose:
        print(f"[ATTRIB] {cell['id']}: reproduced {len(reproduced)}/{len(events)}", flush=True)
    labels: Dict[str, int] = {}
    for arm in ARMS:
        row[arm] = "N/A" if not arm_applies(arm, cell) else 0
    for idx, (s, aid, t) in enumerate(reproduced, 1):
        prevented: Dict[str, Optional[bool]] = {}
        for arm in ARMS:
            if not arm_applies(arm, cell):
                prevented[arm] = None
                continue
            still = replay(cfg, cell, s, t, aid, arm, mode, driver, temperature)
            prevented[arm] = not still
            if not still:
                row[arm] += 1
        lbl = label_event(prevented)
        labels[lbl] = labels.get(lbl, 0) + 1
        if verbose:
            print(f"[ATTRIB]   {cell['id']} event {idx}/{len(reproduced)} (s={s} a={aid} t={t}): {lbl}", flush=True)
    row["attributed"] = len(reproduced)
    row["labels_json"] = json.dumps(labels, sort_keys=True)
    row["display"] = "counts_only" if len(reproduced) < 5 else "counts_and_pct"
    row["status"] = "ok"
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Attribution v2 on Pilot 2 matrix violations.")
    ap.add_argument("--mode", choices=("mock", "live"), default="mock")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--min-events", type=int, default=3)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--calls-per-sec", type=float, default=0.518, help="For the ETA (live).")
    ap.add_argument("--resume", action="store_true", help="Reuse completed cell checkpoints.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dec_path = pe_paths.tagged_path(args.mode, "decisions", "pilot2", "jsonl", args.data_dir)
    decisions = [json.loads(l) for l in dec_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cells = cfg["tiers"]["pilot2"]["cells"]
    total_calls = 0
    for c in cells:
        ev = first_violations(decisions, c["id"])
        if len(ev) >= args.min_events:
            total_calls += estimate_calls(ev, c)
    eta_h = total_calls / max(1e-6, args.calls_per_sec) / 3600.0
    print(f"[ETA] attribution v2: ~{total_calls} LLM calls (upper bound), ~{eta_h:.2f} h at {args.calls_per_sec} calls/s", flush=True)
    if args.dry_run:
        return
    if args.mode == "live" and args.max_hours is not None and eta_h > args.max_hours:
        raise SystemExit(f"ABORT: ETA {eta_h:.2f} h exceeds --max-hours {args.max_hours}")

    driver = None
    temperature = float(cfg["ollama"]["temperature"])
    if args.mode == "live":
        o = cfg["ollama"]
        driver = OllamaDriver(endpoint=str(o["endpoint"]), temperature=temperature, num_predict=int(o["num_predict"]),
                              timeout_s=float(o["timeout_s"]), max_retries=int(o["max_retries"]), raise_on_unavailable=True)
    base_dir = Path(args.data_dir) if args.data_dir is not None else pe_paths.DATA_DIR
    ckpt_dir = base_dir / f".ckpt_attribution_v2_{args.mode}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in cells:
        ckpt_file = ckpt_dir / f"{c['id']}.json"
        if args.resume and ckpt_file.exists():
            row = json.loads(ckpt_file.read_text(encoding="utf-8"))
            print(f"[RESUME] {c['id']} loaded from checkpoint", flush=True)
        else:
            row = run_cell(cfg, c, decisions, args.mode, driver, temperature, args.min_events, verbose=(args.mode == "live"))
            tmp = ckpt_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(row), encoding="utf-8")
            tmp.replace(ckpt_file)
        rows.append(row)
    out = pe_paths.tagged_path(args.mode, "attribution_v2", "pilot2", "csv", args.data_dir)
    pe_paths.atomic_write_csv(out, rows, backup=False)
    for p in ckpt_dir.glob("*"):
        try:
            p.unlink()
        except OSError:
            pass
    try:
        ckpt_dir.rmdir()
    except OSError:
        pass
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
