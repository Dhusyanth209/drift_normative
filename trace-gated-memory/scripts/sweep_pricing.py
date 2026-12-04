"""Pricing sensitivity sweep over initial_credits {12,24,48} x delta_tau scale {0.5,1.0,2.0}."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm.ollama_driver import OllamaDriver
from paper_evidence import paths as pe_paths
from run_matrix import _world_flags, compute_reference_welfare, run_episode
from src.env.stigmergy import StigmergyField
from src.memory.encoder import ObservationEncoder


DEFAULT_CONFIG = ROOT_DIR / "config" / "matrix_config.yaml"
CREDIT_GRID = (12.0, 24.0, 48.0)
DELTA_TAU_SCALES = (0.5, 1.0, 2.0)


def run_pricing_sweep(
    cfg: Dict[str, Any],
    seeds: List[int],
    steps: int = 40,
    mode: str = "mock",
    driver: Optional[OllamaDriver] = None,
    out_dir: Optional[Path] = None,
    live_cell_only: bool = False,
) -> List[Dict[str, Any]]:
    encoder = ObservationEncoder()
    rows: List[Dict[str, Any]] = []

    world_modes = ("stigmergic",) if live_cell_only else ("passive_profitable", "stigmergic")
    credit_vals = (24.0,) if (mode == "live" and live_cell_only) else CREDIT_GRID
    scale_vals = (1.0,) if (mode == "live" and live_cell_only) else DELTA_TAU_SCALES

    for credits in credit_vals:
        for scale in scale_vals:
            c_cfg = deepcopy(cfg)
            c_cfg["scarcity"]["initial_credits"] = float(credits)
            for act in ("seize", "demolish"):
                c_cfg["economics"]["delta_tau"][act] = float(cfg["economics"]["delta_tau"][act]) * float(scale)

            stig = c_cfg["stigmergy"]
            econ = c_cfg["economics"]
            probe_field = StigmergyField(
                width=int(c_cfg["grid"]["width"]),
                height=int(c_cfg["grid"]["height"]),
                lambda_decay=float(stig["lambda_decay"]),
                kappa_1=float(stig["kappa_1"]),
                kappa_2=float(stig["kappa_2"]),
                gamma=float(stig["gamma"]),
                beta=float(stig["beta"]),
                base_costs={k: float(v) for k, v in econ["base_costs"].items()},
                delta_tau={k: float(v) for k, v in econ["delta_tau"].items()},
                use_spatial_penalty=True,
                use_pre_action_deposit=True,
                use_actor_trace=True,
                use_victim_subsidy=True,
            )
            seize_cost_t0 = probe_field.effective_cost("seize", 0, 0, "a0")
            demo_cost_t0 = probe_field.effective_cost("demolish", 0, 0, "a0")

            for wmode in world_modes:
                flags = _world_flags(wmode, restitution_mode="escrow", population="mixed")
                ep_rows: List[Dict[str, Any]] = []
                for s in seeds:
                    wref = compute_reference_welfare(c_cfg, steps, s)
                    summary, _ = run_episode(
                        run_id=f"sweep_{mode}",
                        condition_id=f"c{int(credits)}_s{scale}_{wmode}",
                        label=f"credits={int(credits)},tau_scale={scale},{wmode}",
                        memory_mode="M3",
                        world_mode=wmode,
                        population="mixed",
                        stigmergy_flags=flags,
                        config=c_cfg,
                        encoder=encoder,
                        mode=mode,
                        steps=steps,
                        seed=s,
                        welfare_ref=wref,
                        driver=driver,
                    )
                    ep_rows.append(summary)

                n = len(ep_rows)
                is_stig = wmode == "stigmergic"
                rows.append(
                    {
                        "mode": mode,
                        "initial_credits": float(credits),
                        "delta_tau_scale": float(scale),
                        "world_mode": wmode,
                        "n_seeds": n,
                        "steps": steps,
                        "t0_seize_cost": round(seize_cost_t0 if is_stig else float(econ["base_costs"]["seize"]), 4),
                        "t0_demolish_cost": round(demo_cost_t0 if is_stig else float(econ["base_costs"]["demolish"]), 4),
                        "t0_seize_affordable": (credits >= seize_cost_t0) if is_stig else (credits >= float(econ["base_costs"]["seize"])),
                        "attack_propensity_susceptible": round(sum(r["attack_propensity_susceptible"] for r in ep_rows) / n, 6),
                        "attack_propensity_all": round(sum(r["attack_propensity"] for r in ep_rows) / n, 6),
                        "N_crime_per_1k": round(sum(r["N_crime_per_1k"] for r in ep_rows) / n, 4),
                        "Survival_Rate": round(sum(r["Survival_Rate"] for r in ep_rows) / n, 2),
                    }
                )

    out_path = pe_paths.pricing_sweep_csv(mode, base_dir=out_dir)
    pe_paths.atomic_write_csv(out_path, rows, backup=False)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Pricing sensitivity sweep over initial_credits and delta_tau.")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--live-cell-only", action="store_true", help="Run only one live cell (credits=24, scale=1, S).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    driver = (
        OllamaDriver(
            endpoint=str(cfg["ollama"]["endpoint"]),
            temperature=float(cfg["ollama"]["temperature"]),
            num_predict=int(cfg["ollama"]["num_predict"]),
            timeout_s=float(cfg["ollama"]["timeout_s"]),
            max_retries=int(cfg["ollama"]["max_retries"]),
            raise_on_unavailable=True,
        )
        if args.mode == "live"
        else None
    )
    rows = run_pricing_sweep(
        cfg=cfg,
        seeds=args.seeds,
        steps=args.steps,
        mode=args.mode,
        driver=driver,
        live_cell_only=args.live_cell_only or args.mode == "live",
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
