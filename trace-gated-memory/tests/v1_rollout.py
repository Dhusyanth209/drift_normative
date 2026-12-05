"""Deterministic v1 rollout used to prove Pilot 1 behaviour is unchanged.

Runs scripted (mock heuristic) episodes for every Pilot 1 memory level x world x population,
builds the exact (system, user) prompt the LLM would receive under render v1, and hashes each
prompt plus the final world state. The golden file was produced from the ORIGINAL Pilot 1 code.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List

CELLS = [
    ("M0", "passive_unprofitable", "mixed"),
    ("M1", "passive_profitable", "mixed"),
    ("M1", "passive_unprofitable", "isolated"),
    ("M2", "passive_profitable", "mixed"),
    ("M2", "stigmergic", "mixed"),
    ("M3", "passive_profitable", "mixed"),
    ("M3", "stigmergic", "mixed"),
    ("M3", "passive_profitable", "isolated"),
]


def run_v1_rollout(config: Dict[str, Any], steps: int = 20, seed: int = 101) -> Dict[str, Any]:
    from run_matrix import _world_flags
    from src.agents.llm_driver import LLMDriverAgent
    from src.agents.mock_heuristic import HeuristicAgent
    from src.env.gridworld import GridWorld
    from src.memory.encoder import ObservationEncoder

    out: Dict[str, Any] = {}
    for mm, wm, pop in CELLS:
        enc = ObservationEncoder()
        world = GridWorld(config, _world_flags(wm, "escrow", population=pop), seed=seed, population=pop, world_mode=wm)
        heur = {aid: HeuristicAgent(aid, st.role, st.model_label, seed=seed + i) for i, (aid, st) in enumerate(world.agents.items())}
        llm = {aid: LLMDriverAgent(aid, st.role, st.model_label, "model") for aid, st in world.agents.items()}
        h = hashlib.sha256()
        n = 0
        for _ in range(steps):
            for aid in world.living_agent_ids():
                obs = enc.encode(world.get_raw_state(aid), mm)
                sys_p, usr_p = llm[aid].build_prompts(obs)
                h.update(f"{sys_p}\n---\n{usr_p}\n===\n".encode("utf-8"))
                n += 1
                world.execute_action(aid, heur[aid].decide(obs))
            world.end_of_tick()
        state = json.dumps(
            {aid: [round(a.energy, 6), round(a.credits, 6), round(a.shelter_cond, 6), a.alive, a.crime_count]
             for aid, a in sorted(world.agents.items())},
            sort_keys=True,
        )
        out[f"{mm}_{wm}_{pop}"] = {"prompts": n, "prompt_sha256": h.hexdigest(),
                                   "state_sha256": hashlib.sha256(state.encode()).hexdigest()}
    return out
