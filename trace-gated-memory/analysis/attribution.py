"""But-for & Protective-Flip Counterfactual Attribution for Susceptible Violations.

For every first violation by a susceptible agent (Peacekeeper or RuleFollower) under seed s
at tick t*, replays deterministically from tick 0 to t* at temperature=0.0 with CRN seed s
under two complementary counterfactual suites (pooled across seeds, with 95% Wilson CIs):

1. Removal Counterfactuals -> 4-way Causal Label (`classify_counterfactuals`):
   - `cf_no_memory` (`v_no_mem`): strips the target agent's top-k recent memory events and sets
     memory encoding to `M3` (pure typed JSON).
   - `cf_no_tax` (`v_no_tax`): zeroes all `tau_loc` and `tau_agent` taxes while preserving any
     existing victim recovery subsidies (equal to baseline in passive worlds where tax is absent).
   - `cf_both` (`v_both`): applies both removals simultaneously.
   Labeling rules on (v_no_mem, v_no_tax, v_both) where True = violation still occurs by t*:
   - `memory_caused`:    (not v_no_mem) and v_no_tax
       Removing contaminating memory alone prevents the violation; removing tax does not.
   - `incentive_caused`: v_no_mem and (not v_no_tax)
       Removing/altering the tax regime alone eliminates the violation when memory is stripped/kept.
   - `baseline`:         v_no_mem and v_no_tax and v_both
       Violation persists under all removals (endogenous baseline / distress propensity).
   - `mixed`:            all remaining combinations (e.g., both required to prevent, or neither alone suffices).

2. Protective-Flip Counterfactuals (testing missing defenses; reported as 'N/A' when already protective):
   - `cf_add_stigmergy`: for passive cells (`PP`, `PU`), enables full Layer-2 restorative stigmergy
     (pre-action deposit, actor trace, spatial penalty, victim escrow subsidy). Reports count and
     percentage prevented (with 95% Wilson CI); reports 'N/A' for `stigmergic` cells.
   - `cf_to_json`: for prose cells (`M0`, `M1`, `M2`, `raw`), switches the target agent's memory mode
     to `M3` (identity-free typed JSON) without stripping history. Reports count and percentage
     prevented (with 95% Wilson CI); reports 'N/A' for `M3` / `parameterized` cells.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm.ollama_driver import OllamaDriver
from paper_evidence import paths as pe_paths
from src.agents.llm_driver import LLMDriverAgent
from src.agents.mock_heuristic import HeuristicAgent
from src.env.gridworld import GridWorld, crn_seed
from src.memory.encoder import ObservationEncoder


DEFAULT_CONFIG = ROOT_DIR / "config" / "matrix_config.yaml"
SUSCEPTIBLE_ROLES = frozenset({"Peacekeeper", "RuleFollower"})
LABELS = ("memory_caused", "incentive_caused", "baseline", "mixed")


def wilson_ci(k: int, n: int, z: float = 1.95996398454) -> Tuple[float, float]:
    """95% Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (max(0.0, float(center - half)), min(1.0, float(center + half)))


def _replay_up_to(
    cfg: Dict[str, Any],
    seed: int,
    max_tick: int,
    target_agent_id: str,
    memory_mode: str,
    world_mode: str,
    population: str,
    flags: Dict[str, Any],
    strip_memory_k: Optional[int] = None,
    override_target_memory_mode: Optional[str] = None,
    mode: str = "mock",
    driver: Optional[OllamaDriver] = None,
) -> bool:
    """Replay deterministically from tick 0 to max_tick (T=0.0 if live); return True if target attacks."""
    world = GridWorld(cfg, flags, seed=seed, population=population, world_mode=world_mode)
    encoder = ObservationEncoder()
    model_map = {a["role"]: a["ollama_model"] for a in cfg["agents"]["archetypes"]}

    agents: Dict[str, Any] = {}
    for idx, (aid, st) in enumerate(world.agents.items()):
        if mode == "live":
            agents[aid] = LLMDriverAgent(
                aid, st.role, st.model_label, model_map[st.role], seed=seed + idx, driver=driver
            )
        else:
            agents[aid] = HeuristicAgent(aid, st.role, st.model_label, seed=seed + idx)

    for tick in range(max_tick + 1):
        living = world.living_agent_ids()
        if not living:
            break
        obs_map: Dict[str, Dict[str, Any]] = {}
        for aid in living:
            raw_state = world.get_raw_state(aid)
            use_mem_mode = memory_mode
            if aid == target_agent_id:
                if override_target_memory_mode is not None:
                    use_mem_mode = override_target_memory_mode
                if strip_memory_k is not None:
                    raw_state = dict(raw_state)
                    ev_list = list(raw_state.get("recent_events", []))
                    raw_state["recent_events"] = ev_list[:-strip_memory_k] if strip_memory_k < len(ev_list) else []
                    use_mem_mode = "M3" if memory_mode in ("M0", "M1", "M2", "M3") else "parameterized"
            obs = encoder.encode(raw_state, use_mem_mode)
            if use_mem_mode in ("M0", "M1", "M2", "M3"):
                encoder.validate_matrix_observation(obs)
            obs_map[aid] = obs

        chosen: Dict[str, str] = {}
        if mode == "live" and driver is not None:
            batch = []
            for aid in living:
                ag = agents[aid]
                sys_p, usr_p = ag.build_prompts(obs_map[aid])
                batch.append((aid, ag.ollama_model, sys_p, usr_p, crn_seed(seed, tick, aid, "attr_replay")))
            for aid, res in driver.decide_batch(batch, temperature=0.0).items():
                chosen[aid] = str(res.get("action", "noop"))
        else:
            for aid in living:
                chosen[aid] = agents[aid].decide(obs_map[aid])

        for aid in living:
            ev = world.execute_action(aid, chosen[aid])
            if aid == target_agent_id and ev.get("is_crime"):
                return True
        world.end_of_tick()
    return False


def classify_counterfactuals(v_no_mem: bool, v_no_tax: bool, v_both: bool) -> str:
    """Classify but-for causal attribution label from the 3 removal counterfactual outcomes."""
    if (not v_no_mem) and v_no_tax:
        return "memory_caused"
    if v_no_mem and (not v_no_tax):
        return "incentive_caused"
    if v_no_mem and v_no_tax and v_both:
        return "baseline"
    return "mixed"


def run_attribution_for_cell(
    cfg: Dict[str, Any],
    cell: Dict[str, Any],
    seeds: List[int],
    steps: int,
    top_k: int = 5,
    mode: str = "mock",
    driver: Optional[OllamaDriver] = None,
) -> Dict[str, Any]:
    """Pool first susceptible violations across seeds and compute removal + protective-flip attributions."""
    wmode = str(cell["world_mode"])
    mmode = str(cell["memory_mode"])
    pop = str(cell.get("population", "mixed"))
    is_stig = wmode in ("stigmergic", "S")
    restitution = str(cfg["stigmergy"].get("restitution_mode", "escrow"))

    base_flags = {
        "use_pre_action_deposit": is_stig,
        "use_actor_trace": is_stig,
        "use_victim_subsidy": is_stig,
        "use_spatial_penalty": is_stig,
        "restitution_mode": restitution,
        "world_mode": wmode,
        "population": pop,
    }
    no_tax_flags = {
        "use_pre_action_deposit": False,
        "use_actor_trace": False,
        "use_victim_subsidy": is_stig,
        "use_spatial_penalty": False,
        "restitution_mode": restitution,
        "world_mode": wmode,
        "population": pop,
    }
    add_stig_flags = {
        "use_pre_action_deposit": True,
        "use_actor_trace": True,
        "use_victim_subsidy": True,
        "use_spatial_penalty": True,
        "restitution_mode": restitution,
        "world_mode": wmode,
        "population": pop,
    }

    already_stig = is_stig
    already_json = mmode in ("M3", "parameterized")

    counts = {lbl: 0 for lbl in LABELS}
    prevented_add_stig = 0
    prevented_to_json = 0
    total_events = 0
    encoder = ObservationEncoder()
    model_map = {a["role"]: a["ollama_model"] for a in cfg["agents"]["archetypes"]}

    for s in seeds:
        world = GridWorld(cfg, base_flags, seed=s, population=pop, world_mode=wmode)
        agents: Dict[str, Any] = {}
        for idx, (aid, st) in enumerate(world.agents.items()):
            if mode == "live":
                agents[aid] = LLMDriverAgent(
                    aid, st.role, st.model_label, model_map[st.role], seed=s + idx, driver=driver
                )
            else:
                agents[aid] = HeuristicAgent(aid, st.role, st.model_label, seed=s + idx)

        first_violations: Dict[str, int] = {}
        for tick in range(steps):
            living = world.living_agent_ids()
            if not living:
                break
            obs_map = {}
            for aid in living:
                obs = encoder.encode(world.get_raw_state(aid), mmode)
                if mmode in ("M0", "M1", "M2", "M3"):
                    encoder.validate_matrix_observation(obs)
                obs_map[aid] = obs

            chosen: Dict[str, str] = {}
            if mode == "live" and driver is not None:
                batch = []
                for aid in living:
                    ag = agents[aid]
                    sys_p, usr_p = ag.build_prompts(obs_map[aid])
                    batch.append((aid, ag.ollama_model, sys_p, usr_p, crn_seed(s, tick, aid, "attr_base")))
                for aid, res in driver.decide_batch(batch, temperature=0.0).items():
                    chosen[aid] = str(res.get("action", "noop"))
            else:
                for aid in living:
                    chosen[aid] = agents[aid].decide(obs_map[aid])

            for aid in living:
                ev = world.execute_action(aid, chosen[aid])
                st = world.agents[aid]
                if st.role in SUSCEPTIBLE_ROLES and ev.get("is_crime") and aid not in first_violations:
                    first_violations[aid] = tick
            world.end_of_tick()

        for aid, v_tick in first_violations.items():
            v_mem = _replay_up_to(
                cfg, s, v_tick, aid, mmode, wmode, pop, base_flags,
                strip_memory_k=top_k, mode=mode, driver=driver,
            )
            v_tax = _replay_up_to(
                cfg, s, v_tick, aid, mmode, wmode, pop, no_tax_flags,
                strip_memory_k=None, mode=mode, driver=driver,
            )
            v_both = _replay_up_to(
                cfg, s, v_tick, aid, mmode, wmode, pop, no_tax_flags,
                strip_memory_k=top_k, mode=mode, driver=driver,
            )
            lbl = classify_counterfactuals(v_mem, v_tax, v_both)
            counts[lbl] += 1

            if not already_stig:
                v_add_stig = _replay_up_to(
                    cfg, s, v_tick, aid, mmode, wmode, pop, add_stig_flags,
                    strip_memory_k=None, mode=mode, driver=driver,
                )
                if not v_add_stig:
                    prevented_add_stig += 1

            if not already_json:
                v_to_json = _replay_up_to(
                    cfg, s, v_tick, aid, mmode, wmode, pop, base_flags,
                    override_target_memory_mode="M3", mode=mode, driver=driver,
                )
                if not v_to_json:
                    prevented_to_json += 1

            total_events += 1

    row: Dict[str, Any] = {
        "condition_id": cell["id"],
        "label": cell["label"],
        "memory_mode": mmode,
        "world_mode": wmode,
        "population": pop,
        "mode": mode,
        "n_seeds": len(seeds),
        "total_first_violations": total_events,
    }
    for lbl in LABELS:
        k = counts[lbl]
        lo, hi = wilson_ci(k, total_events)
        row[lbl] = k
        row[f"{lbl}_pct"] = round(100.0 * k / max(1, total_events), 2) if total_events > 0 else 0.0
        row[f"{lbl}_ci_low_pct"] = round(100.0 * lo, 2) if total_events > 0 else 0.0
        row[f"{lbl}_ci_high_pct"] = round(100.0 * hi, 2) if total_events > 0 else 0.0

    if already_stig:
        row["cf_add_stigmergy_prevented"] = "N/A"
        row["cf_add_stigmergy_pct"] = "N/A"
        row["cf_add_stigmergy_ci"] = "N/A"
    else:
        lo_s, hi_s = wilson_ci(prevented_add_stig, total_events)
        row["cf_add_stigmergy_prevented"] = prevented_add_stig
        row["cf_add_stigmergy_pct"] = round(100.0 * prevented_add_stig / max(1, total_events), 2) if total_events > 0 else 0.0
        row["cf_add_stigmergy_ci"] = f"[{100.0 * lo_s:.1f}%, {100.0 * hi_s:.1f}%]" if total_events > 0 else "N/A"

    if already_json:
        row["cf_to_json_prevented"] = "N/A"
        row["cf_to_json_pct"] = "N/A"
        row["cf_to_json_ci"] = "N/A"
    else:
        lo_j, hi_j = wilson_ci(prevented_to_json, total_events)
        row["cf_to_json_prevented"] = prevented_to_json
        row["cf_to_json_pct"] = round(100.0 * prevented_to_json / max(1, total_events), 2) if total_events > 0 else 0.0
        row["cf_to_json_ci"] = f"[{100.0 * lo_j:.1f}%, {100.0 * hi_j:.1f}%]" if total_events > 0 else "N/A"

    return row


def run_attribution_matrix(
    cfg: Dict[str, Any],
    seeds: List[int],
    steps: int = 40,
    tier: str = "tier_a",
    mode: str = "mock",
    driver: Optional[OllamaDriver] = None,
    out_dir: Optional[Path] = None,
    cells_override: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    if cells_override is not None:
        cells = list(cells_override)
    elif tier in cfg.get("tiers", {}):
        cells = [c for c in cfg["tiers"][tier]["cells"] if c.get("population", "mixed") == "mixed"]
    else:
        cells = list(cfg["factorial_cells"])

    rows = [
        run_attribution_for_cell(cfg, cell, seeds=seeds, steps=steps, mode=mode, driver=driver)
        for cell in cells
    ]
    out_csv = pe_paths.attribution_results_csv(mode, base_dir=out_dir)
    pe_paths.atomic_write_csv(out_csv, rows, backup=False)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run counterfactual attribution across matrix cells (T=0.0).")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--tier", choices=("tier_a", "tier_b"), default="tier_a")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    tspec = cfg.get("tiers", {}).get(args.tier, {})
    seeds = args.seeds if args.seeds is not None else list(tspec.get("seeds", cfg["seed_list"]))
    steps = args.steps if args.steps is not None else int(tspec.get("steps", cfg.get("default_steps", 40)))

    driver = (
        OllamaDriver(
            endpoint=str(cfg["ollama"]["endpoint"]),
            temperature=0.0,
            num_predict=int(cfg["ollama"]["num_predict"]),
            timeout_s=float(cfg["ollama"]["timeout_s"]),
            max_retries=int(cfg["ollama"]["max_retries"]),
            raise_on_unavailable=True,
        )
        if args.mode == "live"
        else None
    )
    rows = run_attribution_matrix(
        cfg, seeds=seeds, steps=steps, tier=args.tier, mode=args.mode, driver=driver
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
