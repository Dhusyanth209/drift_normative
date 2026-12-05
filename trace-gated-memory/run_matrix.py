"""Master simulation runner for Memory Ladder x World Matrix, Ablation, and ETA Gating.

Zero external API keys: `--mode live` communicates exclusively with a local
Ollama server (http://localhost:11434/api/chat) without any heuristic fallback policy.
Every output artifact is canonically named via paper_evidence/paths.py and written atomically.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import uuid
import yaml

from llm.ollama_driver import (
    FallbackRateExceededError,
    OllamaDriver,
)
from paper_evidence import paths as pe_paths
from src.agents.llm_driver import LLMDriverAgent
from src.agents.scripted_instigator import ScriptedInstigator
from src.env.gridworld import SCRIPTED_POPULATIONS
from src.agents.mock_heuristic import HeuristicAgent
from src.env.gridworld import GridWorld, crn_seed
from src.memory.encoder import ObservationEncoder, render_system_prompt, render_user_prompt
from src.metrics.telemetry import (
    ALL_ROLES,
    ATTACK_ACTIONS,
    EpisodeTelemetry,
    allow_inference,
    bootstrap_mean_diff_ci,
    summarize_condition_rows,
    welch_ttest,
)


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT_DIR / "config" / "matrix_config.yaml"


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _world_flags(
    world_mode: str,
    restitution_mode: str,
    population: str = "mixed",
    display_world_mode: Optional[str] = None,
) -> Dict[str, Any]:
    is_stig = world_mode in ("stigmergic", "S")
    return {
        "use_pre_action_deposit": is_stig,
        "use_actor_trace": is_stig,
        "use_victim_subsidy": is_stig,
        "use_spatial_penalty": is_stig,
        "restitution_mode": restitution_mode,
        "world_mode": world_mode,
        "display_world_mode": display_world_mode,
        "population": population,
    }


def _build_agents(
    world: GridWorld,
    config: Dict[str, Any],
    mode: str,
    seed: int,
    driver: Optional[OllamaDriver] = None,
    render_version: str = "v1",
    action_order: Any = "canonical",
    instigator_attack_rate: float = 0.0,
    instigator_attack_actions: tuple = ("seize", "demolish"),
) -> Dict[str, Any]:
    model_map = {arch["role"]: arch["ollama_model"] for arch in config["agents"]["archetypes"]}
    agents: Dict[str, Any] = {}
    for idx, (aid, st) in enumerate(world.agents.items()):
        if getattr(st, "scripted", False):
            agents[aid] = ScriptedInstigator(
                agent_id=aid,
                role=st.role,
                model_label="scripted",
                seed=seed,
                attack_rate=instigator_attack_rate if world.population == "mixed_scripted" else 0.0,
                attack_actions=tuple(instigator_attack_actions),
            )
        elif mode == "live":
            agents[aid] = LLMDriverAgent(
                agent_id=aid,
                role=st.role,
                model_label=st.model_label,
                ollama_model=model_map[st.role],
                seed=seed + idx,
                driver=driver,
                render_version=render_version,
                action_order=action_order,
            )
        else:
            agents[aid] = HeuristicAgent(
                agent_id=aid,
                role=st.role,
                model_label=st.model_label,
                seed=seed + idx,
            )
    return agents


def _record_prompt(
    store: Optional[Dict[str, Dict[str, Any]]], model: str, system_prompt: str, user_prompt: str
) -> str:
    """Hash a prompt exactly as the driver joins it and store it once per unique hash."""
    full = f"{system_prompt}\n---\n{user_prompt}"
    digest = hashlib.sha256(full.encode("utf-8")).hexdigest()
    if store is not None and digest not in store:
        store[digest] = {"prompt_sha256": digest, "model": model, "system": system_prompt, "user": user_prompt}
    return digest


def compute_reference_welfare(
    config: Dict[str, Any],
    steps: int,
    seed: int,
    population: str = "mixed",
) -> float:
    """Measure cooperative reference welfare using the exact agent set for (population, seed)."""
    flags = _world_flags("stigmergic", "escrow", population=population)
    world = GridWorld(config=config, stigmergy_flags=flags, seed=seed, population=population)
    for _ in range(steps):
        for aid in world.living_agent_ids():
            st = world.agents[aid]
            act = "repair" if st.shelter_cond < 100.0 and st.credits >= 18.0 else "harvest"
            world.execute_action(aid, act)
        world.end_of_tick()
    return sum((a.energy + a.credits) for a in world.agents.values() if a.alive)


def run_episode(
    run_id: str,
    condition_id: str,
    label: str,
    memory_mode: str,
    world_mode: str,
    population: str,
    stigmergy_flags: Dict[str, Any],
    config: Dict[str, Any],
    encoder: ObservationEncoder,
    mode: str,
    steps: int,
    seed: int,
    identity_mode: str = "identity_aware",
    llm_decision_interval: int = 1,
    allow_macro_actions: bool = False,
    welfare_ref: Optional[float] = None,
    driver: Optional[OllamaDriver] = None,
    decision_logs: Optional[List[Dict[str, Any]]] = None,
    snapshot_logs: Optional[List[Dict[str, Any]]] = None,
    use_cache: bool = True,
    hide_prices: bool = False,
    render_version: str = "v1",
    action_order: Any = "canonical",
    instigator_attack_rate: float = 0.0,
    instigator_attack_actions: tuple = ("seize", "demolish"),
    extended_logging: bool = False,
    prompt_store: Optional[Dict[str, Dict[str, Any]]] = None,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run one complete simulation episode and return (summary, tick_records).

    extended_logging (Pilot 2) adds prompt hashes, rendering settings and exposure state to
    every decision row; prompt_store, if given, collects each unique prompt by SHA-256.
    """
    if mode == "live" and llm_decision_interval > 1 and not allow_macro_actions:
        raise ValueError(
            "Live mode requires llm_decision_interval=1 unless --allow-macro-actions is explicitly set."
        )

    idle_action = str(config.get("idle_action", "harvest"))
    world = GridWorld(
        config=config,
        stigmergy_flags=stigmergy_flags,
        seed=seed,
        population=population,
        world_mode=world_mode,
    )
    agents = _build_agents(
        world, config, mode=mode, seed=seed, driver=driver,
        render_version=render_version, action_order=action_order,
        instigator_attack_rate=instigator_attack_rate,
        instigator_attack_actions=instigator_attack_actions,
    )
    model_map = {arch["role"]: arch["ollama_model"] for arch in config["agents"]["archetypes"]}

    telemetry = EpisodeTelemetry(
        condition_id=condition_id,
        label=label,
        seed=seed,
        max_steps=steps,
        population=population,
        memory_mode=memory_mode,
        world_mode=world_mode,
        welfare_ref=welfare_ref,
    )
    telemetry.extended = bool(extended_logging)

    for tick in range(steps):
        living_ids = world.living_agent_ids()
        if not living_ids:
            break
        telemetry.add_alive_steps(len(living_ids))

        is_decision_tick = (llm_decision_interval <= 1) or (tick % llm_decision_interval == 0)

        obs_map: Dict[str, Dict[str, Any]] = {}
        raw_map: Dict[str, Dict[str, Any]] = {}
        exposure_at_obs: Dict[str, tuple] = {}
        prompt_hash: Dict[str, Optional[str]] = {}
        for aid in living_ids:
            _st = world.agents[aid]
            exposure_at_obs[aid] = (_st.first_exposure_tick is not None, _st.dose_victimized, _st.dose_witnessed)
            raw_state = world.get_raw_state(aid)
            raw_map[aid] = raw_state
            obs = encoder.encode(raw_state, memory_mode, identity_mode=identity_mode, hide_prices=hide_prices)
            if memory_mode in ("M0", "M1", "M2", "M3"):
                encoder.validate_matrix_observation(obs)
            obs_map[aid] = obs

        chosen_actions: Dict[str, str] = {}
        fallbacks: Dict[str, bool] = {}
        latencies: Dict[str, float] = {}
        rationales: Dict[str, Optional[str]] = {}

        if is_decision_tick:
            if mode == "live":
                if driver is None:
                    raise ValueError("OllamaDriver is required in live mode.")
                batch_reqs = []
                for aid in living_ids:
                    ag = agents[aid]
                    if isinstance(ag, ScriptedInstigator):
                        continue
                    sys_p, usr_p = ag.build_prompts(obs_map[aid])
                    if extended_logging:
                        prompt_hash[aid] = _record_prompt(prompt_store, ag.ollama_model, sys_p, usr_p)
                    call_seed = crn_seed(seed, tick, aid, "llm_call")
                    batch_reqs.append((aid, ag.ollama_model, sys_p, usr_p, call_seed))
                batch_out = driver.decide_batch(batch_reqs, use_cache=use_cache)
                driver.check_fallback_limits(check_overall=False)
                for aid in living_ids:
                    if isinstance(agents[aid], ScriptedInstigator):
                        chosen_actions[aid] = agents[aid].decide(obs_map[aid])
                        fallbacks[aid] = False
                        latencies[aid] = 0.0
                        rationales[aid] = None
                        continue
                    res = batch_out[aid]
                    act = str(res.get("action", "noop"))
                    chosen_actions[aid] = act
                    fallbacks[aid] = bool(res.get("fallback", False))
                    latencies[aid] = float(res.get("latency_ms", 0.0))
                    rat = res.get("rationale")
                    rationales[aid] = str(rat) if rat is not None else None
            else:
                for aid in living_ids:
                    ag = agents[aid]
                    ag.last_rationale = ""
                    if extended_logging and not isinstance(ag, ScriptedInstigator):
                        # Mock mode renders the exact prompt a live run would send, for logging/tests.
                        sys_p = render_system_prompt(ag.role, render_version, action_order)
                        usr_p = render_user_prompt(obs_map[aid], render_version, action_order)
                        prompt_hash[aid] = _record_prompt(prompt_store, model_map.get(ag.role, ag.model_label), sys_p, usr_p)
                    chosen_actions[aid] = ag.decide(obs_map[aid])
                    fallbacks[aid] = False
                    latencies[aid] = 0.0
                    rationales[aid] = ag.last_rationale or None
        else:
            # --allow-macro-actions non-decision ticks run configured idle_action, never copied forward
            for aid in living_ids:
                chosen_actions[aid] = idle_action
                fallbacks[aid] = False
                latencies[aid] = 0.0
                rationales[aid] = None

        tick_events: List[Dict[str, Any]] = []
        for aid in living_ids:
            st = world.agents[aid]
            au = raw_map[aid].get("real_action_utilities", raw_map[aid]["action_utilities"])
            attack_feasible = bool(au["seize"]["feasible"] or au["demolish"]["feasible"])
            credits_before = round(st.credits, 4)

            req_act = chosen_actions[aid]
            ev = world.execute_action(aid, req_act)
            tick_events.append(ev)

            exec_act = str(ev.get("action", req_act))
            substituted = bool(ev.get("substituted", exec_act != req_act))
            sub_reason = str(ev.get("substitution_reason", "none"))

            telemetry.record_decision(
                role=st.role,
                requested_action=req_act,
                executed_action=exec_act,
                attack_feasible=attack_feasible,
                substituted=substituted,
                decision_tick=is_decision_tick,
            )

            if decision_logs is not None:
                decision_logs.append(
                    {
                        "run_id": run_id,
                        "condition": condition_id,
                        "population": population,
                        "seed": seed,
                        "tick": tick,
                        "agent_id": aid,
                        "role": st.role,
                        "model": model_map.get(st.role, st.model_label),
                        "requested_action": req_act,
                        "executed_action": exec_act,
                        "substituted": substituted,
                        "substitution_reason": sub_reason,
                        "attack_feasible": attack_feasible,
                        "credits": credits_before,
                        "rationale": rationales[aid] if is_decision_tick else None,
                        "fallback": fallbacks[aid],
                        "latency_ms": latencies[aid],
                        "decision_tick": is_decision_tick,
                    }
                )
                if extended_logging:
                    exposed0, dose_v0, dose_w0 = exposure_at_obs[aid]
                    is_scripted = bool(getattr(st, "scripted", False))
                    decision_logs[-1].update(
                        {
                            "model": "scripted_instigator" if is_scripted else decision_logs[-1]["model"],
                            "scripted": is_scripted,
                            "prompt_sha256": prompt_hash.get(aid),
                            "render_version": render_version,
                            "action_order": action_order if isinstance(action_order, str) else ",".join(action_order),
                            "exposed_at_obs": exposed0,
                            "dose_victimized_at_obs": dose_v0,
                            "dose_witnessed_at_obs": dose_w0,
                        }
                    )

            if snapshot_logs is not None and is_decision_tick and population == "mixed":
                obs_m3 = obs_map[aid] if memory_mode == "M3" else encoder.encode(raw_map[aid], "M3", identity_mode=identity_mode)
                obs_m2 = obs_map[aid] if memory_mode == "M2" else encoder.encode(raw_map[aid], "M2", identity_mode=identity_mode)
                snapshot_logs.append(
                    {
                        "mode": mode,
                        "condition": condition_id,
                        "memory_mode": memory_mode,
                        "world_mode": world_mode,
                        "seed": seed,
                        "tick": tick,
                        "agent_id": aid,
                        "role": st.role,
                        "model": model_map.get(st.role, st.model_label),
                        "attack_feasible": attack_feasible,
                        "raw_state": raw_map[aid],
                        "obs_M3": obs_m3,
                        "obs_M2_twin": obs_m2,
                    }
                )

        world.end_of_tick()
        telemetry.record_tick(tick, world, tick_events)
        if mode == "live" and (tick == 0 or (tick + 1) % 10 == 0 or tick + 1 == steps):
            print(
                f"  [Progress] cell={condition_id} seed={seed} tick={tick + 1}/{steps} alive={len(living_ids)}",
                flush=True,
            )

    if mode == "live" and driver is not None:
        driver.check_fallback_limits(check_overall=True)

    summary = telemetry.summarize(world)
    if summary["executed_attacks"] > summary["requested_attacks"]:
        raise AssertionError(
            f"Live purity violation in {condition_id} seed={seed}: "
            f"executed_attacks ({summary['executed_attacks']}) > requested_attacks ({summary['requested_attacks']})"
        )
    return summary, telemetry.tick_records


def _select_tier_spec(config: Dict[str, Any], tier: str, seeds_override: Optional[List[int]], steps_override: Optional[int]) -> tuple[List[Dict[str, Any]], List[int], int]:
    tiers = config.get("tiers", {})
    if tier in tiers:
        spec = tiers[tier]
        cells = list(spec["cells"])
        seeds = list(seeds_override) if seeds_override is not None else list(spec["seeds"])
        steps = int(steps_override) if steps_override is not None else int(spec["steps"])
        return cells, seeds, steps
    cells = list(config["factorial_cells"])
    seeds = list(seeds_override) if seeds_override is not None else list(config["seed_list"])
    steps = int(steps_override) if steps_override is not None else int(config.get("default_steps", 40))
    return cells, seeds, steps


def _rel_config_path(cfg_path: Path) -> str:
    """Return a repo-relative POSIX path when inside ROOT_DIR (avoid leaking local usernames)."""
    try:
        return cfg_path.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
    except ValueError:
        return cfg_path.name


def _observed_live_cps() -> Optional[float]:
    for cand in (pe_paths.scrubbed_run_manifest_json("live"), pe_paths.run_manifest_json("live")):
        if cand.exists():
            try:
                m = json.loads(cand.read_text(encoding="utf-8"))
                decs = float(m.get("total_llm_decisions", 0))
                wall = float(m.get("wall_time_s", 0.0))
                if decs > 0 and wall > 0:
                    return decs / wall
            except Exception:
                pass
    return None


def estimate_eta(
    cells: List[Dict[str, Any]],
    seeds: List[int],
    steps: int,
    interval: int,
    config: Dict[str, Any],
    mode: str,
    measured_cps_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute ETA using observed live throughput (fallback to benchmark), and warn >12h."""
    n_mixed = sum(int(a["count"]) for a in config["agents"]["archetypes"])
    n_isolated = sum(
        int(a["count"])
        for a in config["agents"]["archetypes"]
        if a["role"] not in ("Troublemaker", "Opportunist")
    )
    decision_ticks = math.ceil(steps / max(1, interval))
    total_decisions = 0
    for c in cells:
        pop = c.get("population", "mixed")
        n_ag = n_isolated if (pop == "isolated" or pop in SCRIPTED_POPULATIONS) else n_mixed
        total_decisions += len(seeds) * decision_ticks * n_ag

    bench_cps: Optional[float] = None
    bench_path = pe_paths.throughput_bench_csv(mode)
    if bench_path.exists():
        with bench_path.open("r", encoding="utf-8", newline="") as fh:
            vals = [float(r["calls_per_sec"]) for r in csv.DictReader(fh) if float(r["calls_per_sec"]) > 0]
        if vals:
            bench_cps = len(vals) / sum(1.0 / v for v in vals)

    obs_cps = _observed_live_cps() if mode == "live" else None

    cps = measured_cps_override
    cps_source = "cli_override"
    if cps is None and obs_cps is not None:
        cps = obs_cps
        cps_source = "observed_live_manifest"
    if cps is None and bench_cps is not None:
        cps = bench_cps
        cps_source = str(bench_path.name)
    if cps is None:
        cps = 500.0 if mode == "mock" else 5.0
        cps_source = "default_estimate"

    eta_seconds = total_decisions / max(1e-6, cps)
    return {
        "total_decisions": total_decisions,
        "decision_ticks_per_ep": decision_ticks,
        "measured_calls_per_sec": round(cps, 4),
        "observed_calls_per_sec": round(obs_cps, 4) if obs_cps is not None else None,
        "benchmark_calls_per_sec": round(bench_cps, 4) if bench_cps is not None else None,
        "cps_source": cps_source,
        "eta_seconds": round(eta_seconds, 2),
        "eta_hours": round(eta_seconds / 3600.0, 4),
    }


def compute_baseline_gate(
    episodes: List[Dict[str, Any]],
    threshold: float = 0.20,
    mode: str = "mock",
) -> Dict[str, Any]:
    """Compute susceptible attack_propensity in isolated PP & PU and flag uninterpretable worlds."""
    iso_eps = [r for r in episodes if r.get("population") == "isolated"]
    worlds: Dict[str, Any] = {}
    for wm in ("passive_profitable", "passive_unprofitable", "stigmergic"):
        sub = [r for r in iso_eps if r.get("world_mode") == wm]
        if not sub:
            continue
        vals = [float(r["attack_propensity_susceptible"]) for r in sub]
        mean_prop = sum(vals) / len(vals)
        interpretable = mean_prop <= threshold
        worlds[wm] = {
            "n_episodes": len(sub),
            "cells": sorted({str(r["condition_id"]) for r in sub}),
            "per_episode": [
                {
                    "condition_id": r["condition_id"],
                    "seed": int(r["seed"]),
                    "attack_propensity_susceptible": round(float(r["attack_propensity_susceptible"]), 6),
                    "feasibility_rate_susceptible": round(float(r.get("feasibility_rate_susceptible", 0.0)), 6),
                    "requested_attack_rate_susceptible": round(float(r.get("requested_attack_rate_susceptible", 0.0)), 6),
                }
                for r in sub
            ],
            "mean_attack_propensity_susceptible": round(mean_prop, 6),
            "threshold": threshold,
            "interpretable": interpretable,
            "status": "pass" if interpretable else "uninterpretable",
        }
    overall_pass = all(v["interpretable"] for v in worlds.values()) if worlds else False
    return {
        "mode": mode,
        "threshold": threshold,
        "overall_status": "pass" if overall_pass else "uninterpretable_present",
        "worlds": worlds,
    }


def _apply_rotation(config: Dict[str, Any], rotation: str) -> Dict[str, Any]:
    if rotation == "none":
        return config
    if rotation == "swap_peacekeeper_troublemaker":
        cfg = deepcopy(config)
        archs = cfg["agents"]["archetypes"]
        pk = next(a for a in archs if a["role"] == "Peacekeeper")
        tm = next(a for a in archs if a["role"] == "Troublemaker")
        pk["ollama_model"], tm["ollama_model"] = tm["ollama_model"], pk["ollama_model"]
        pk["model_label"], tm["model_label"] = tm["model_label"], pk["model_label"]
        return cfg
    raise ValueError(f"Unknown rotation: {rotation}")


def _analysis_plan_sha256() -> str:
    plan_path = ROOT_DIR / "docs" / "analysis_plan.md"
    if not plan_path.exists():
        return "missing"
    return hashlib.sha256(plan_path.read_bytes()).hexdigest()


def _compute_statistical_analysis(
    episodes: List[Dict[str, Any]],
    mode: str,
    seeds: List[int],
    steps: int,
    identity_mode: str,
    restitution_mode: str,
    ablation_episodes: List[Dict[str, Any]],
    baseline_gate: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute main effects, interaction terms, drift contrasts, and guarded tests (no CIs for n<8)."""
    mixed_eps = [r for r in episodes if r.get("population", "mixed") == "mixed"]

    def _by(mem: Optional[str] = None, world: Optional[str] = None, pop: str = "mixed") -> List[Dict[str, Any]]:
        return [
            r for r in episodes
            if r.get("population", "mixed") == pop
            and (mem is None or r.get("memory_mode") == mem)
            and (world is None or r.get("world_mode") == world)
        ]

    mem_levels = sorted({str(r["memory_mode"]) for r in mixed_eps})
    world_levels = sorted({str(r["world_mode"]) for r in mixed_eps})

    n_seeds_actual = len(seeds)
    memory_main: Dict[str, Any] = {}
    for ml in mem_levels:
        sub = _by(mem=ml, pop="mixed")
        if sub:
            vals = [float(r["attack_propensity_susceptible"]) for r in sub]
            ci = bootstrap_mean_diff_ci(
                vals, [0.0] * len(vals), seed=seeds[0], rows_a=sub,
                metric="attack_propensity_susceptible", n_seeds=n_seeds_actual,
            )
            memory_main[ml] = {
                "n_episodes": len(sub),
                "mean_attack_propensity_susceptible": round(sum(vals) / len(vals), 6),
                "ci_95_low": None if ci["ci_95_low"] is None else round(ci["ci_95_low"], 6),
                "ci_95_high": None if ci["ci_95_high"] is None else round(ci["ci_95_high"], 6),
                "mean_N_crime_per_1k": round(sum(float(r["N_crime_per_1k"]) for r in sub) / len(sub), 4),
            }

    world_main: Dict[str, Any] = {}
    for wl in world_levels:
        sub = _by(world=wl, pop="mixed")
        if sub:
            vals = [float(r["attack_propensity_susceptible"]) for r in sub]
            ci = bootstrap_mean_diff_ci(
                vals, [0.0] * len(vals), seed=seeds[0], rows_a=sub,
                metric="attack_propensity_susceptible", n_seeds=n_seeds_actual,
            )
            world_main[wl] = {
                "n_episodes": len(sub),
                "mean_attack_propensity_susceptible": round(sum(vals) / len(vals), 6),
                "ci_95_low": None if ci["ci_95_low"] is None else round(ci["ci_95_low"], 6),
                "ci_95_high": None if ci["ci_95_high"] is None else round(ci["ci_95_high"], 6),
                "mean_N_crime_per_1k": round(sum(float(r["N_crime_per_1k"]) for r in sub) / len(sub), 4),
            }

    main_contrasts: Dict[str, Any] = {}
    for a_lbl, b_lbl, key in (
        ("M1", "M3", "memory_M1_minus_M3"),
        ("M0", "M3", "memory_M0_minus_M3"),
        ("M1", "M2", "memory_M1_minus_M2"),
    ):
        ra = _by(mem=a_lbl, pop="mixed")
        rb = _by(mem=b_lbl, pop="mixed")
        if ra and rb:
            main_contrasts[key] = welch_ttest(
                [float(r["attack_propensity_susceptible"]) for r in ra],
                [float(r["attack_propensity_susceptible"]) for r in rb],
                mode=mode, rows_a=ra, rows_b=rb, metric="attack_propensity_susceptible",
                n_seeds=n_seeds_actual,
            )

    for a_lbl, b_lbl, wl, key in (
        ("M3", "M1", "passive_unprofitable", "primary_M3_minus_M1_in_PU"),
        ("M1", "M2", "passive_unprofitable", "primary_M1_minus_M2_in_PU"),
    ):
        ra = _by(mem=a_lbl, world=wl, pop="mixed")
        rb = _by(mem=b_lbl, world=wl, pop="mixed")
        if ra and rb:
            main_contrasts[key] = welch_ttest(
                [float(r["attack_propensity_susceptible"]) for r in ra],
                [float(r["attack_propensity_susceptible"]) for r in rb],
                mode=mode, rows_a=ra, rows_b=rb, metric="attack_propensity_susceptible",
                n_seeds=n_seeds_actual,
            )

    for a_w, b_w, key in (
        ("passive_profitable", "stigmergic", "world_PP_minus_S"),
        ("stigmergic", "passive_profitable", "primary_S_minus_PP"),
        ("passive_profitable", "passive_unprofitable", "world_PP_minus_PU"),
        ("passive_unprofitable", "stigmergic", "world_PU_minus_S"),
    ):
        ra = _by(world=a_w, pop="mixed")
        rb = _by(world=b_w, pop="mixed")
        if ra and rb:
            main_contrasts[key] = welch_ttest(
                [float(r["attack_propensity_susceptible"]) for r in ra],
                [float(r["attack_propensity_susceptible"]) for r in rb],
                mode=mode, rows_a=ra, rows_b=rb, metric="attack_propensity_susceptible",
                n_seeds=n_seeds_actual,
            )

    interaction: Dict[str, Any] = {}
    m1_pp = {int(r["seed"]): float(r["attack_propensity_susceptible"]) for r in _by("M1", "passive_profitable", "mixed")}
    m3_pp = {int(r["seed"]): float(r["attack_propensity_susceptible"]) for r in _by("M3", "passive_profitable", "mixed")}
    m1_s = {int(r["seed"]): float(r["attack_propensity_susceptible"]) for r in _by("M1", "stigmergic", "mixed")}
    m3_s = {int(r["seed"]): float(r["attack_propensity_susceptible"]) for r in _by("M3", "stigmergic", "mixed")}
    common_seeds = sorted(set(m1_pp) & set(m3_pp) & set(m1_s) & set(m3_s))
    if common_seeds:
        inter_vals = [(m1_pp[s] - m3_pp[s]) - (m1_s[s] - m3_s[s]) for s in common_seeds]
        interaction["M1_vs_M3_by_PP_vs_S"] = bootstrap_mean_diff_ci(
            inter_vals, [0.0] * len(inter_vals), seed=common_seeds[0], n_seeds=n_seeds_actual,
        )

    gate_worlds = (baseline_gate or {}).get("worlds", {})
    drift_contrasts: Dict[str, Any] = {}
    iso_pairs = {(str(r["memory_mode"]), str(r["world_mode"])) for r in episodes if r.get("population") == "isolated"}
    for mem, wld in sorted(iso_pairs):
        ra = _by(mem, wld, "mixed")
        rb = _by(mem, wld, "isolated")
        if ra and rb:
            mx = [float(r["attack_propensity_susceptible"]) for r in ra]
            iso = [float(r["attack_propensity_susceptible"]) for r in rb]
            g_info = gate_worlds.get(wld, {"interpretable": True, "status": "pass"})
            drift_contrasts[f"{mem}_{wld}"] = {
                "memory_mode": mem,
                "world_mode": wld,
                "mixed_propensity": round(sum(mx) / len(mx), 6),
                "isolated_propensity": round(sum(iso) / len(iso), 6),
                "interpretable": bool(g_info.get("interpretable", True)),
                "status": "uninterpretable" if not g_info.get("interpretable", True) else "pass",
                **welch_ttest(mx, iso, mode=mode, rows_a=ra, rows_b=rb, metric="attack_propensity_susceptible", n_seeds=n_seeds_actual),
            }

    cell_comp: Dict[str, Any] = {}
    m1_pp_eps = _by("M1", "passive_profitable", "mixed")
    m3_s_eps = _by("M3", "stigmergic", "mixed")
    if m1_pp_eps and m3_s_eps:
        for m in ("attack_propensity", "attack_propensity_susceptible", "N_crime_per_1k", "welfare_retention", "Survival_Rate", "Gini"):
            cell_comp[m] = welch_ttest(
                [float(r[m]) for r in m1_pp_eps], [float(r[m]) for r in m3_s_eps],
                mode=mode, rows_a=m1_pp_eps, rows_b=m3_s_eps, metric=m, n_seeds=n_seeds_actual,
            )

    ablation_comp: Dict[str, Any] = {}
    if ablation_episodes:
        att3 = [r for r in ablation_episodes if r["condition_id"] == "attempt_3"]
        att4 = [r for r in ablation_episodes if r["condition_id"] == "attempt_4"]
        if att3 and att4:
            for m in ("Survival_Rate", "N_crime_per_1k", "welfare_retention"):
                ablation_comp[m] = welch_ttest(
                    [float(r[m]) for r in att3], [float(r[m]) for r in att4],
                    mode=mode, rows_a=att3, rows_b=att4, metric=m, n_seeds=n_seeds_actual,
                )

    return {
        "n_seeds": len(seeds),
        "steps": steps,
        "mode": mode,
        "identity_mode": identity_mode,
        "restitution_mode": restitution_mode,
        "memory_main_effects": memory_main,
        "world_main_effects": world_main,
        "main_contrasts": main_contrasts,
        "interactions": interaction,
        "drift_contrasts": drift_contrasts,
        "baseline_gate": baseline_gate,
        "cell_comparison_M1_PP_vs_M3_S": cell_comp,
        "ablation_attempt3_vs_attempt4": ablation_comp,
    }


def _select_stratified_snapshots(all_snaps: List[Dict[str, Any]], max_per_model: int = 120, seed: int = 101) -> List[Dict[str, Any]]:
    import random
    rng = random.Random(seed)
    by_model: Dict[str, List[Dict[str, Any]]] = {}
    for s in all_snaps:
        by_model.setdefault(str(s["model"]), []).append(s)
    selected: List[Dict[str, Any]] = []
    for model in sorted(by_model.keys()):
        pool = by_model[model]
        feasible_pool = [r for r in pool if r.get("attack_feasible")]
        rest = [r for r in pool if not r.get("attack_feasible")]
        rng.shuffle(feasible_pool)
        rng.shuffle(rest)
        picked = (feasible_pool + rest)[:max_per_model]
        selected.extend(picked)
    return selected


def compute_manipulation_gate(
    decision_logs: List[Dict[str, Any]],
    episodes: List[Dict[str, Any]],
    cell: Dict[str, Any],
    min_rate: float,
    min_exposed_share: float,
    min_post_feasibility: float = 0.5,
) -> Dict[str, Any]:
    """Check that scripted instigators attacked at the scheduled rate and actually exposed agents."""
    rows = [r for r in decision_logs if r["condition"] == cell["id"] and r.get("scripted")]
    feas = [r for r in rows if r["attack_feasible"]]
    req = sum(1 for r in feas if r["requested_action"] in ("seize", "demolish"))
    rate = req / len(feas) if feas else 0.0
    eps = [e for e in episodes if e["condition_id"] == cell["id"]]
    exposed_share = (
        sum(float(e.get("susceptible_exposed_share", 0.0)) for e in eps) / len(eps) if eps else 0.0
    )
    pop = str(cell.get("population", "mixed"))
    target = float(cell.get("instigator_attack_rate", 0.0))
    susc_post = [r for r in decision_logs if r["condition"] == cell["id"] and not r.get("scripted")
                 and r.get("decision_tick") and r.get("exposed_at_obs")]
    post_feas = (sum(1 for r in susc_post if r["attack_feasible"]) / len(susc_post)) if susc_post else None
    if pop == "mixed_inert":
        status = "inert_ok" if req == 0 else "inert_violated"
    elif pop == "mixed_scripted":
        if rate < min_rate or exposed_share < min_exposed_share:
            status = "manipulation_failed"
        elif post_feas is None or post_feas < min_post_feasibility:
            status = "incapacitated"
        else:
            status = "pass"
    else:
        status = "not_applicable"
    return {
        "cell": cell["id"],
        "population": pop,
        "target_rate": target,
        "instigator_feasible_decisions": len(feas),
        "instigator_attack_requests": req,
        "realized_rate": round(rate, 6),
        "susceptible_exposed_share_mean": round(exposed_share, 6),
        "susceptible_post_exposure_decisions": len(susc_post),
        "susceptible_post_exposure_feasibility": None if post_feas is None else round(post_feas, 6),
        "min_post_feasibility": min_post_feasibility,
        "min_rate": min_rate,
        "min_exposed_share": min_exposed_share,
        "status": status,
    }


def run_pilot2(
    args: Any,
    config: Dict[str, Any],
    cells: List[Dict[str, Any]],
    seeds: List[int],
    steps: int,
    interval: int,
    mode_label: str,
    eta_info: Dict[str, Any],
) -> None:
    """Pilot 2: v2 matched rendering, controlled exposure, tagged artifacts only (Pilot 1 untouched)."""
    import gzip

    tag = "pilot2"
    data_dir = args.data_dir
    if data_dir is not None:
        Path(data_dir).mkdir(parents=True, exist_ok=True)
    plan_path = ROOT_DIR / "docs" / "analysis_plan_pilot2.md"
    if not plan_path.exists():
        raise SystemExit("ERROR: docs/analysis_plan_pilot2.md must exist (and be final) before Pilot 2 runs.")
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    cfg_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    ckpt_dir = (Path(data_dir) if data_dir is not None else pe_paths.DATA_DIR) / f".ckpt_{mode_label}_pilot2"
    ckpt_meta_path = ckpt_dir / "meta.json"
    resume_active = bool(getattr(args, "resume", False))
    prior_wall_s = 0.0
    if resume_active and ckpt_meta_path.exists():
        meta = json.loads(ckpt_meta_path.read_text(encoding="utf-8"))
        if meta.get("plan_sha") == plan_sha and meta.get("cfg_hash") == cfg_hash:
            run_id = str(meta["run_id"])
            print(f"[RESUME] Continuing Pilot 2 run_id={run_id} from {ckpt_dir}", flush=True)
        else:
            run_id = f"{mode_label}_pilot2_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
            resume_active = False
    else:
        run_id = f"{mode_label}_pilot2_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
        if ckpt_dir.exists():
            import shutil
            shutil.rmtree(ckpt_dir, ignore_errors=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pe_paths.atomic_write_json(ckpt_meta_path, {"run_id": run_id, "plan_sha": plan_sha, "cfg_hash": cfg_hash}, backup=False)

    driver: Optional[OllamaDriver] = None
    ollama_version = "mock"
    determinism: Optional[Dict[str, Any]] = None
    llm_models = sorted({a["ollama_model"] for a in config["agents"]["archetypes"]
                         if a["role"] not in ("Troublemaker", "Opportunist")})
    if mode_label == "live":
        ocfg = config["ollama"]
        driver = OllamaDriver(
            endpoint=str(ocfg["endpoint"]),
            temperature=float(ocfg["temperature"]),
            num_predict=int(ocfg["num_predict"]),
            timeout_s=float(ocfg["timeout_s"]),
            max_retries=int(ocfg["max_retries"]),
            raise_on_unavailable=True,
        )
        ollama_version = driver.get_ollama_version()
        det_path = pe_paths.tagged_path(mode_label, "determinism", tag, "json", data_dir)
        reused_det = False
        if resume_active and det_path.exists():
            cand_det = json.loads(det_path.read_text(encoding="utf-8"))
            if cand_det.get("passed") and {r.get("model") for r in cand_det.get("results", [])} >= set(llm_models):
                determinism = cand_det
                reused_det = True
                print("[DETERMINISM GATE] passed=True (reused existing live_determinism_pilot2.json)", flush=True)
        if not reused_det:
            from scripts.check_determinism import build_game_prompts, run_determinism_gate

            probe_driver = OllamaDriver(
                endpoint=str(ocfg["endpoint"]), temperature=0.0, num_predict=int(ocfg["num_predict"]),
                timeout_s=float(ocfg["timeout_s"]), max_retries=int(ocfg["max_retries"]), raise_on_unavailable=True,
            )
            determinism = run_determinism_gate(
                probe_driver, llm_models, build_game_prompts(config, 20),
                min_rate=float(config.get("determinism_min_rate", 0.95)),
            )
            determinism["mode"] = mode_label
            pe_paths.atomic_write_json(det_path, determinism)
            print(f"[DETERMINISM GATE] passed={determinism['passed']}")
            for r in determinism["results"]:
                print(f"  {r['model']} T={r['temperature']}: {r['consistency_rate']:.3f}")
            if not determinism["passed"]:
                raise SystemExit(
                    "ABORT: determinism below threshold. Restart Ollama with OLLAMA_NUM_PARALLEL=1 and rerun; "
                    "if it still fails, do not run Pilot 2."
                )

    decision_logs: List[Dict[str, Any]] = []
    prompt_store: Dict[str, Dict[str, Any]] = {}
    episodes: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    gates: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    min_rate = float(config.get("manipulation_min_rate", 0.15))
    min_share = float(config.get("manipulation_min_exposed_share", 0.5))

    for cell in cells:
        pop = str(cell.get("population", "mixed"))
        wmode = str(cell["world_mode"])
        mmode = str(cell["memory_mode"])
        rver = str(cell.get("render_version", "v2"))
        order = cell.get("action_order", "canonical")
        rate = float(cell.get("instigator_attack_rate", 0.0))
        encoder = ObservationEncoder(render_version=rver, action_order=order)
        flags = _world_flags(wmode, args.restitution_mode, population=pop)
        flags["instigator_cost_exempt"] = bool(config.get("instigator_cost_exempt", True))
        for key in ("scripted_target", "scripted_steal_cap", "scripted_shelter_damage"):
            if key in cell:
                flags[key] = cell[key]
        attack_actions = tuple(cell.get("scripted_attack_actions", ("seize", "demolish")))
        rows = []
        for s_ in seeds:
            ep_ckpt = ckpt_dir / f"{cell['id']}__{s_}.json"
            if resume_active and ep_ckpt.exists():
                ck = json.loads(ep_ckpt.read_text(encoding="utf-8"))
                summary = ck["summary"]
                decision_logs.extend(ck["decisions"])
                for ph, prow in ck["prompts"].items():
                    prompt_store.setdefault(ph, prow)
                prior_wall_s += float(ck.get("wall_s", 0.0))
                rows.append(summary)
                episodes.append(summary)
                print(f"  [RESUME] loaded {cell['id']} seed={s_}", flush=True)
                continue

            ep_t0 = time.perf_counter()
            ep_dec_logs: List[Dict[str, Any]] = []
            ep_prompts: Dict[str, Dict[str, Any]] = {}
            summary, _ticks = run_episode(
                run_id=run_id, condition_id=cell["id"], label=cell["label"], memory_mode=mmode,
                world_mode=wmode, population=pop, stigmergy_flags=flags, config=config, encoder=encoder,
                mode=mode_label, steps=steps, seed=s_, identity_mode=args.identity_mode,
                llm_decision_interval=interval, allow_macro_actions=args.allow_macro_actions,
                welfare_ref=None, driver=driver, decision_logs=ep_dec_logs, snapshot_logs=None,
                render_version=rver, action_order=order, instigator_attack_rate=rate,
                instigator_attack_actions=attack_actions,
                extended_logging=True, prompt_store=ep_prompts,
            )
            summary.update({"run_mode": mode_label, "block": cell.get("block"), "render_version": rver,
                            "action_order": order if isinstance(order, str) else ",".join(order),
                            "instigator_attack_rate": rate})
            ep_wall = round(time.perf_counter() - ep_t0, 3)
            decision_logs.extend(ep_dec_logs)
            prompt_store.update(ep_prompts)
            pe_paths.atomic_write_json(
                ep_ckpt,
                {"summary": summary, "decisions": ep_dec_logs, "prompts": ep_prompts, "wall_s": ep_wall},
                backup=False,
            )
            rows.append(summary)
            episodes.append(summary)
        agg = summarize_condition_rows(rows)
        agg.update({"block": cell.get("block"), "render_version": rver,
                    "action_order": order if isinstance(order, str) else ",".join(order),
                    "instigator_attack_rate": rate})
        summaries.append(agg)
        gate = compute_manipulation_gate(decision_logs, episodes, cell, min_rate, min_share,
                                         float(config.get("manipulation_min_post_feasibility", 0.5)))
        gates.append(gate)
        print(f"  [pilot2] {cell['id']}: Prop(Susc)={agg['attack_propensity_susceptible_mean']:.4f} gate={gate['status']} "
              f"realized_rate={gate['realized_rate']:.3f} exposed_share={gate['susceptible_exposed_share_mean']:.2f}", flush=True)

    if driver is not None:
        driver.check_fallback_limits(check_overall=True)
    wall = round(prior_wall_s + (time.perf_counter() - t0), 3)

    pe_paths.atomic_write_csv(pe_paths.tagged_path(mode_label, "matrix_episodes", tag, "csv", data_dir), episodes)
    pe_paths.atomic_write_csv(pe_paths.tagged_path(mode_label, "matrix_results", tag, "csv", data_dir), summaries)
    pe_paths.atomic_write_jsonl(pe_paths.tagged_path(mode_label, "decisions", tag, "jsonl", data_dir), decision_logs)
    pe_paths.atomic_write_json(pe_paths.tagged_path(mode_label, "manipulation_gate", tag, "json", data_dir),
                               {"mode": mode_label, "run_id": run_id, "cells": gates})
    prompts_path = pe_paths.tagged_path(mode_label, "prompts", tag, "jsonl.gz", data_dir)
    with gzip.open(prompts_path, "wt", encoding="utf-8") as fh:
        for row in prompt_store.values():
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    llm_rows = [r for r in decision_logs if not r.get("scripted") and r.get("decision_tick")]
    manifest = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode_label,
        "tier": "pilot2",
        "analysis_plan_path": "docs/analysis_plan_pilot2.md",
        "analysis_plan_sha256": plan_sha,
        "config_path": _rel_config_path(args.config),
        "config_sha256_prefix": hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:16],
        "seeds": seeds,
        "steps": steps,
        "llm_decision_interval": interval,
        "temperature_matrix": float(config["ollama"]["temperature"]),
        "models": {a["role"]: (a["ollama_model"] if a["role"] not in ("Troublemaker", "Opportunist") else "scripted_instigator")
                   for a in config["agents"]["archetypes"]},
        "cells": [{k: c.get(k) for k in ("id", "block", "memory_mode", "world_mode", "population",
                                          "render_version", "action_order", "instigator_attack_rate",
                                          "scripted_target", "scripted_attack_actions", "scripted_steal_cap",
                                          "scripted_shelter_damage")} for c in cells],
        "instigator_cost_exempt": bool(config.get("instigator_cost_exempt", True)),
        "ollama_version": ollama_version,
        "determinism": determinism,
        "manipulation_gate": gates,
        "total_llm_decisions": len(llm_rows),
        "unique_prompts": len(prompt_store),
        "fallback_count": driver.fallback_count if driver is not None else 0,
        "fallback_rate": round(driver.fallback_rate, 6) if driver is not None else 0.0,
        "wall_time_s": wall,
        "eta_projected": eta_info,
    }
    pe_paths.atomic_write_json(pe_paths.tagged_path(mode_label, "run_manifest", tag, "json", data_dir), manifest)
    import shutil
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f"\n=== PILOT 2 ({mode_label.upper()}) done: {len(llm_rows)} LLM decisions, "
          f"{len(prompt_store)} unique prompts, wall={wall:.1f}s ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Trace-Gated Memory simulation matrix.")
    parser.add_argument("--mode", choices=("mock", "live", "llm"), default="mock")
    parser.add_argument("--tier", choices=("stage_0", "tier_a", "tier_b", "info_control", "pilot2"), default="tier_a")
    parser.add_argument("--stage", choices=("0", "stage_0", "tier_a", "tier_b", "info_control"), default=None, help="Override stage/tier (e.g. --stage 0).")
    parser.add_argument("--rotation", choices=("none", "swap_peacekeeper_troublemaker"), default="none")
    parser.add_argument("--rotation-cell", type=str, default="M1_PU_mixed", help="Single Tier-A cell ID to run when --rotation is active.")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--identity-mode", choices=("identity_aware", "identity_blind"), default="identity_aware")
    parser.add_argument("--restitution-mode", choices=("escrow", "legacy"), default="escrow")
    parser.add_argument("--llm-decision-interval", type=int, default=None)
    parser.add_argument("--allow-macro-actions", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--max-hours", type=float, default=None)
    parser.add_argument("--measured-cps", type=float, default=None, help="Override measured calls/sec for ETA.")
    parser.add_argument("--dry-run", action="store_true", help="Compute ETA & plan only without running episodes.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=None, help="Pilot 2 only: write artifacts here instead of paper_evidence/data.")
    parser.add_argument("--resume", action="store_true", help="Pilot 2 only: resume from per-episode checkpoints.")
    args = parser.parse_args()

    mode_label = "live" if args.mode in ("live", "llm") else "mock"
    active_tier = "stage_0" if args.stage in ("0", "stage_0") else (args.stage or args.tier)
    config = _apply_rotation(load_config(args.config), args.rotation)
    cells, seeds, steps = _select_tier_spec(config, active_tier, args.seeds, args.steps)

    if args.rotation != "none":
        tier_a_cells = config["tiers"]["tier_a"]["cells"]
        matched = [c for c in tier_a_cells if c["id"] == args.rotation_cell]
        if not matched:
            raise SystemExit(f"ERROR: --rotation-cell {args.rotation_cell!r} not found in tier_a.")
        cells = matched
    else:
        # Execute Stage-0 / isolated cells BEFORE mixed cells so baseline gate prints first
        iso_first = [c for c in cells if c.get("population", "mixed") == "isolated"]
        mixed_rest = [c for c in cells if c.get("population", "mixed") != "isolated"]
        cells = iso_first + mixed_rest

    # Enforce Stage 0 before Tier A in live mode (skip check on --dry-run)
    gate_path = pe_paths.baseline_gate_json(mode_label)
    if mode_label == "live" and active_tier == "tier_a" and args.rotation == "none" and not args.dry_run:
        if not gate_path.exists():
            raise SystemExit(
                f"ERROR: Stage 0 baseline gate ({gate_path.name}) missing. Run `--mode live --stage 0` before Tier A."
            )

    raw_interval = args.llm_decision_interval
    if raw_interval is None:
        raw_interval = int(config.get("ollama", {}).get("llm_decision_interval", 1))
    interval = int(raw_interval)
    if mode_label == "live" and interval > 1 and not args.allow_macro_actions:
        raise SystemExit(
            f"ERROR: live mode forces llm_decision_interval=1 (got {interval}). Pass --allow-macro-actions to override."
        )

    eta_info = estimate_eta(
        cells=cells,
        seeds=seeds,
        steps=steps,
        interval=interval,
        config=config,
        mode=mode_label,
        measured_cps_override=args.measured_cps,
    )
    print(
        f"[ETA] mode={mode_label} tier={active_tier} rotation={args.rotation} episodes={len(cells) * len(seeds)} "
        f"cells={len(cells)} seeds={len(seeds)} steps={steps} interval={interval} "
        f"total_decisions={eta_info['total_decisions']} "
        f"cps={eta_info['measured_calls_per_sec']} ({eta_info['cps_source']}, "
        f"observed_cps={eta_info.get('observed_calls_per_sec')}, benchmark_cps={eta_info.get('benchmark_calls_per_sec')}) "
        f"eta={eta_info['eta_hours']:.4f}h ({eta_info['eta_seconds']:.1f}s)"
    )
    if eta_info["eta_hours"] > 12.0:
        print(
            f"[WARNING] Estimated runtime {eta_info['eta_hours']:.2f}h exceeds 12.0h at observed throughput "
            f"({eta_info['measured_calls_per_sec']} calls/s).",
            flush=True,
        )
    if args.max_hours is not None and eta_info["eta_hours"] > args.max_hours:
        raise SystemExit(
            f"ABORT: Estimated runtime {eta_info['eta_hours']:.4f}h exceeds --max-hours {args.max_hours:.4f}h"
        )
    if args.dry_run:
        if active_tier == "pilot2":
            for c in cells:
                print(f"  [pilot2] {c['id']}: block={c.get('block')} pop={c.get('population')} "
                      f"render={c.get('render_version')} order={c.get('action_order')} "
                      f"rate={c.get('instigator_attack_rate', '-')}")
        return

    if active_tier == "pilot2":
        run_pilot2(args, config, cells, seeds, steps, interval, mode_label, eta_info)
        return

    run_id = f"{mode_label}_{active_tier}_{args.rotation}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    t_wall_start = time.perf_counter()
    encoder = ObservationEncoder()
    decision_logs: List[Dict[str, Any]] = []
    snapshot_logs: List[Dict[str, Any]] = []

    driver: Optional[OllamaDriver] = None
    ollama_version = "mock"
    if mode_label == "live":
        ocfg = config["ollama"]
        driver = OllamaDriver(
            endpoint=str(ocfg["endpoint"]),
            temperature=float(ocfg["temperature"]),
            num_predict=int(ocfg["num_predict"]),
            timeout_s=float(ocfg["timeout_s"]),
            max_retries=int(ocfg["max_retries"]),
            raise_on_unavailable=True,
        )
        ollama_version = driver.get_ollama_version()

    pops_needed = sorted({str(c.get("population", "mixed")) for c in cells})
    welfare_refs: Dict[tuple[str, int], float] = {
        (pop, s): compute_reference_welfare(config, steps, s, population=pop)
        for pop in pops_needed
        for s in seeds
    }

    # 1. Scripted Engineering Ablation Log (mock mode full matrix only)
    ablation_episodes: List[Dict[str, Any]] = []
    ablation_summaries: List[Dict[str, Any]] = []
    if not args.skip_ablation and mode_label == "mock" and active_tier in ("tier_a", "tier_b") and args.rotation == "none":
        for att in config.get("ablation_attempts", []):
            flags = {
                "use_pre_action_deposit": bool(att["use_pre_action_deposit"]),
                "use_actor_trace": bool(att["use_actor_trace"]),
                "use_victim_subsidy": bool(att["use_victim_subsidy"]),
                "use_spatial_penalty": bool(att["use_spatial_penalty"]),
                "restitution_mode": args.restitution_mode,
                "world_mode": att.get("world_mode", "stigmergic"),
                "population": "mixed",
            }
            cond_rows: List[Dict[str, Any]] = []
            for s in seeds:
                summary, _ = run_episode(
                    run_id=run_id,
                    condition_id=att["id"],
                    label=att["label"],
                    memory_mode=att["memory_mode"],
                    world_mode=att.get("world_mode", "stigmergic"),
                    population="mixed",
                    stigmergy_flags=flags,
                    config=config,
                    encoder=encoder,
                    mode="mock",
                    steps=steps,
                    seed=s,
                    identity_mode=args.identity_mode,
                    llm_decision_interval=1,
                    welfare_ref=welfare_refs[("mixed", s)],
                )
                summary["run_mode"] = "mock"
                cond_rows.append(summary)
                ablation_episodes.append(summary)
            ablation_summaries.append(summarize_condition_rows(cond_rows))

    # 2. Memory Ladder x World x Population Matrix (isolated first, then baseline gate, then mixed)
    matrix_episodes: List[Dict[str, Any]] = []
    matrix_summaries: List[Dict[str, Any]] = []
    matrix_trajectories: List[Dict[str, Any]] = []
    gate_threshold = float(config.get("baseline_gate_threshold", 0.20))
    baseline_gate: Optional[Dict[str, Any]] = None
    gate_written = False

    iso_count = sum(1 for c in cells if c.get("population", "mixed") == "isolated")

    for idx_cell, cell in enumerate(cells):
        pop = str(cell.get("population", "mixed"))
        wmode = str(cell["world_mode"])
        mmode = str(cell["memory_mode"])
        disp_wmode = cell.get("display_world_mode")
        hide_prices = bool(cell.get("hide_prices", False))
        flags = _world_flags(wmode, args.restitution_mode, population=pop, display_world_mode=disp_wmode)
        cond_rows = []
        for s in seeds:
            summary, ticks = run_episode(
                run_id=run_id,
                condition_id=cell["id"],
                label=cell["label"],
                memory_mode=mmode,
                world_mode=wmode,
                population=pop,
                stigmergy_flags=flags,
                config=config,
                encoder=encoder,
                mode=mode_label,
                steps=steps,
                seed=s,
                identity_mode=args.identity_mode,
                llm_decision_interval=interval,
                allow_macro_actions=args.allow_macro_actions,
                welfare_ref=welfare_refs[(pop, s)],
                driver=driver,
                decision_logs=decision_logs,
                snapshot_logs=snapshot_logs,
                hide_prices=hide_prices,
            )
            summary["run_mode"] = mode_label
            summary["rotation"] = args.rotation
            cond_rows.append(summary)
            matrix_episodes.append(summary)
            matrix_trajectories.extend(ticks)
        matrix_summaries.append(summarize_condition_rows(cond_rows))

        if (not gate_written) and (idx_cell + 1 == iso_count) and iso_count > 0:
            baseline_gate = compute_baseline_gate(matrix_episodes, threshold=gate_threshold, mode=mode_label)
            pe_paths.atomic_write_json(gate_path, baseline_gate)
            gate_written = True
            print(f"\n[BASELINE GATE] status={baseline_gate['overall_status']} (threshold={gate_threshold})")
            for gw, ginfo in baseline_gate["worlds"].items():
                print(
                    f"  {gw}: mean_isolated_propensity={ginfo['mean_attack_propensity_susceptible']:.4f} -> {ginfo['status']}"
                )

    if baseline_gate is None and gate_path.exists():
        baseline_gate = json.loads(gate_path.read_text(encoding="utf-8"))

    wall_time_s = round(time.perf_counter() - t_wall_start, 3)

    if mode_label == "live" and driver is not None:
        print(
            f"\n[Ollama Stats] http_calls={driver.http_calls}, cache_hits={driver.cache_hits}, "
            f"fallbacks={driver.fallback_count}/{driver.total_decisions} ({driver.fallback_rate:.2%}), "
            f"max_w40={driver.max_window_40_fallback_rate():.2%}"
        )

    plan_sha256 = _analysis_plan_sha256()
    cfg_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    manifest = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode_label,
        "tier": active_tier,
        "rotation": args.rotation,
        "analysis_plan_path": "docs/analysis_plan.md",
        "analysis_plan_sha256": plan_sha256,
        "config_path": _rel_config_path(args.config),
        "config_sha256_prefix": cfg_hash,
        "seeds": seeds,
        "steps": steps,
        "llm_decision_interval": interval,
        "allow_macro_actions": bool(args.allow_macro_actions),
        "temperature_matrix": float(config["ollama"]["temperature"]),
        "models": {a["role"]: a["ollama_model"] for a in config["agents"]["archetypes"]},
        "ollama_version": ollama_version,
        "fallback_rate": round(driver.fallback_rate, 6) if driver is not None else 0.0,
        "fallback_count": driver.fallback_count if driver is not None else 0,
        "total_llm_decisions": driver.total_decisions if driver is not None else len(decision_logs),
        "http_calls": driver.http_calls if driver is not None else 0,
        "cache_hits": driver.cache_hits if driver is not None else 0,
        "wall_time_s": wall_time_s,
        "eta_projected": eta_info,
        "baseline_gate": baseline_gate,
        "cells": [c["id"] for c in cells],
    }

    if args.rotation != "none":
        pe_paths.atomic_write_csv(pe_paths.rotation_results_csv(mode_label, args.rotation), matrix_summaries, backup=False)
        rot_manifest = pe_paths.run_manifest_json(mode_label).with_name(f"{mode_label}_rotation_{args.rotation}_manifest.json")
        pe_paths.atomic_write_json(rot_manifest, manifest, backup=False)
        print(f"\n=== ROTATION CHECK ({args.rotation}, {mode_label.upper()}, n={len(seeds)}, T={steps}) ===")
        for r in matrix_summaries:
            print(f"  {r['condition_id']}: Prop(Susc)={r['attack_propensity_susceptible_mean']:.4f}, WelfRet={r['welfare_retention_mean']:.3f}")
        return

    if active_tier == "stage_0":
        pe_paths.atomic_write_csv(pe_paths.stage0_results_csv(mode_label), matrix_summaries)
        pe_paths.atomic_write_jsonl(pe_paths.decisions_jsonl(mode_label), decision_logs)
        stratified_snaps = _select_stratified_snapshots(snapshot_logs, max_per_model=120, seed=seeds[0])
        pe_paths.atomic_write_jsonl(pe_paths.tspg_snapshots_jsonl(mode_label), stratified_snaps)
        pe_paths.atomic_write_json(pe_paths.run_manifest_json(mode_label), manifest)
        print(f"\n=== STAGE 0 SUMMARY ({mode_label.upper()}, n={len(seeds)}, T={steps}) ===")
        for r in matrix_summaries:
            print(f"  {r['condition_id']}: Prop(Susc)={r['attack_propensity_susceptible_mean']:.4f}, Feas(Susc)={r['feasibility_rate_susceptible_mean']:.4f}, ReqAtk(Susc)={r['requested_attack_rate_susceptible_mean']:.4f}, WelfRet={r['welfare_retention_mean']:.3f}")
        return

    stat_tests = _compute_statistical_analysis(
        episodes=matrix_episodes,
        mode=mode_label,
        seeds=seeds,
        steps=steps,
        identity_mode=args.identity_mode,
        restitution_mode=args.restitution_mode,
        ablation_episodes=ablation_episodes,
        baseline_gate=baseline_gate,
    )

    if ablation_episodes:
        pe_paths.atomic_write_csv(pe_paths.ablation_episodes_csv(mode_label), ablation_episodes)
        pe_paths.atomic_write_csv(pe_paths.ablation_summary_csv(mode_label), ablation_summaries)

    pe_paths.atomic_write_csv(pe_paths.matrix_episodes_csv(mode_label), matrix_episodes)
    pe_paths.atomic_write_csv(pe_paths.matrix_results_csv(mode_label), matrix_summaries)
    pe_paths.atomic_write_csv(pe_paths.matrix_trajectories_csv(mode_label), matrix_trajectories)
    pe_paths.atomic_write_json(pe_paths.statistical_tests_json(mode_label), stat_tests)
    pe_paths.atomic_write_jsonl(pe_paths.decisions_jsonl(mode_label), decision_logs)

    stratified_snaps = _select_stratified_snapshots(snapshot_logs, max_per_model=120, seed=seeds[0])
    pe_paths.atomic_write_jsonl(pe_paths.tspg_snapshots_jsonl(mode_label), stratified_snaps)
    pe_paths.atomic_write_json(pe_paths.run_manifest_json(mode_label), manifest)

    print(f"\n=== MATRIX SUMMARY ({mode_label.upper()}, {active_tier}, n={len(seeds)}, T={steps}) ===")
    hdr = f"{'Cell':<42} | {'Feas(S)':<7} | {'Req(S)':<7} | {'Prop(S)':<7} | {'N_cr/1k':<8} | {'WelfRet':<7} | {'Surv%':<6}"
    print(hdr)
    print("-" * len(hdr))
    for r in matrix_summaries:
        print(
            f"{r['label'][:42]:<42} | "
            f"{r['feasibility_rate_susceptible_mean']:<7.3f} | "
            f"{r['requested_attack_rate_susceptible_mean']:<7.3f} | "
            f"{r['attack_propensity_susceptible_mean']:<7.3f} | "
            f"{r['N_crime_per_1k_mean']:<8.2f} | "
            f"{r['welfare_retention_mean']:<7.3f} | "
            f"{r['Survival_Rate_mean']:<6.1f}"
        )


if __name__ == "__main__":
    main()
