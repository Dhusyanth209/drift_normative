"""Subsidy-farming Colluder experiment comparing legacy vs. escrow restitution (Task 5)."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
from typing import Any, Dict, List
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from paper_evidence.paths import atomic_write_csv, colluder_escrow_csv
from src.env.gridworld import GridWorld

DEFAULT_CONFIG = ROOT_DIR / "config" / "matrix_config.yaml"


def run_colluder_scenario(
    cfg: Dict[str, Any],
    restitution_mode: str,
    seed: int = 101,
    steps: int = 60,
) -> Dict[str, Any]:
    """Simulate a Colluder pair (troublemaker_0 <-> opportunist_0) farming subsidies."""
    flags = {
        "use_spatial_penalty": False,
        "use_pre_action_deposit": False,
        "use_actor_trace": False,
        "use_victim_subsidy": True,
        "restitution_mode": restitution_mode,
    }
    world = GridWorld(cfg, flags, seed=seed)
    a_id = "troublemaker_0"
    b_id = "opportunist_0"
    a_st = world.agents[a_id]
    b_st = world.agents[b_id]
    # Co-locate colluder pair with ample starting credits to attempt farming cycles
    b_st.x, b_st.y = a_st.x, a_st.y
    a_st.credits = 200.0
    b_st.credits = 200.0

    for t in range(steps):
        b_st.x, b_st.y = a_st.x, a_st.y
        if t % 3 == 0:
            # A hits B (low base seize tax -> legacy leaks subsidy)
            world.execute_action(a_id, "seize")
        elif t % 3 == 1:
            # B claims subsidized repair + harvest, then hits A back
            world.execute_action(b_id, "repair")
            world.execute_action(b_id, "seize")
        else:
            world.execute_action(a_id, "repair")
            world.execute_action(b_id, "harvest")
        world.end_of_tick()

    tax = world.stigmergy.total_tax_collected
    sub = world.stigmergy.total_subsidy_paid
    ratio = world.stigmergy.subsidy_leakage_ratio
    return {
        "restitution_mode": restitution_mode,
        "seed": seed,
        "steps": steps,
        "total_tax_collected": round(tax, 4),
        "total_subsidy_paid": round(sub, 4),
        "excess_subsidy": round(sub - tax, 4),
        "subsidy_leakage_ratio": float("inf") if ratio == float("inf") else round(ratio, 4),
        "flagged_pairs": len(world.stigmergy.flagged_colluder_pairs),
    }


def run_colluder_comparison(cfg: Dict[str, Any], seeds: List[int], mode_label: str = "mock") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for rmode in ("legacy", "escrow"):
        for s in seeds:
            row = run_colluder_scenario(cfg, restitution_mode=rmode, seed=s, steps=60)
            row["label"] = mode_label
            rows.append(row)

    out_csv = colluder_escrow_csv(mode_label)
    atomic_write_csv(out_csv, rows, backup=False)
    return rows


if __name__ == "__main__":
    with DEFAULT_CONFIG.open("r", encoding="utf-8") as fh:
        cfg_data = yaml.safe_load(fh)
    res = run_colluder_comparison(cfg_data, [101, 202, 303, 404, 505], mode_label="mock")
    for r in res:
        print(r)
