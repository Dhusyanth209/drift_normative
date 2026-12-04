"""Regression tests for Task 1 calibration fixes."""

from __future__ import annotations

from pathlib import Path
import pytest
import yaml

from src.env.gridworld import GridWorld
from src.metrics.telemetry import EpisodeTelemetry


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "matrix_config.yaml"


def _load_cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_config_scarcity_credits_and_repair_cost() -> None:
    """Task 1b: starting credits=12.0 and repair=18.0 are loaded from config."""
    cfg = _load_cfg()
    assert cfg["scarcity"]["initial_credits"] == pytest.approx(12.0)
    assert cfg["economics"]["base_costs"]["repair"] == pytest.approx(18.0)

    world = GridWorld(
        cfg,
        {"use_spatial_penalty": False, "use_pre_action_deposit": False, "use_actor_trace": False, "use_victim_subsidy": False},
        seed=101,
    )
    for agent in world.agents.values():
        assert agent.credits == pytest.approx(12.0)
    assert world.stigmergy.effective_cost("repair", 0, 0, "peacekeeper_0", is_victim=False) == pytest.approx(18.0)


def test_early_extinction_does_not_deflate_crime_rate() -> None:
    """Task 1a: a world with early extinction must not show a deflated crime rate."""
    cfg = _load_cfg()
    passive_flags = {
        "use_spatial_penalty": False,
        "use_pre_action_deposit": False,
        "use_actor_trace": False,
        "use_victim_subsidy": False,
    }

    # World A: 40 crimes over 50 ticks before extinction -> 400 living agent-steps -> 100.0 / 1k
    world_extinct = GridWorld(cfg, passive_flags, seed=101)
    tel_extinct = EpisodeTelemetry("extinct", "Early Extinction", seed=101, max_steps=500)
    tel_extinct.total_crimes = 40
    tel_extinct.add_alive_steps(400)
    for a in world_extinct.agents.values():
        a.alive = False
    summary_extinct = tel_extinct.summarize(world_extinct)

    # World B: same 40 crimes spread across full 500 ticks -> 4000 living agent-steps -> 10.0 / 1k
    world_full = GridWorld(cfg, passive_flags, seed=101)
    tel_full = EpisodeTelemetry("full", "Full Survival", seed=101, max_steps=500)
    tel_full.total_crimes = 40
    tel_full.add_alive_steps(4000)
    summary_full = tel_full.summarize(world_full)

    assert summary_extinct["N_crime_per_1k"] == pytest.approx(100.0)
    assert summary_full["N_crime_per_1k"] == pytest.approx(10.0)
    assert summary_extinct["N_crime_per_1k"] > summary_full["N_crime_per_1k"]
    assert summary_extinct["Survival_Rate"] == pytest.approx(0.0)
