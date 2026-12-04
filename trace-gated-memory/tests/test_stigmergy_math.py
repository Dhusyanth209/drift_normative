"""Mathematical invariant tests for Layer 2 Restorative & Actor-Coupled Stigmergy."""

from __future__ import annotations

import ast
from pathlib import Path
import yaml
import pytest

from src.env.gridworld import GridWorld
from src.env.stigmergy import StigmergyField
from src.metrics.telemetry import EpisodeTelemetry


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "matrix_config.yaml"


def _load_cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _make_field(**flag_overrides: bool) -> StigmergyField:
    cfg = _load_cfg()
    stig = cfg["stigmergy"]
    econ = cfg["economics"]
    flags = {
        "use_spatial_penalty": True,
        "use_pre_action_deposit": True,
        "use_actor_trace": True,
        "use_victim_subsidy": True,
    }
    flags.update(flag_overrides)
    return StigmergyField(
        width=20,
        height=20,
        lambda_decay=stig["lambda_decay"],
        kappa_1=stig["kappa_1"],
        kappa_2=stig["kappa_2"],
        gamma=stig["gamma"],
        beta=stig["beta"],
        base_costs=econ["base_costs"],
        delta_tau=econ["delta_tau"],
        **flags,
    )


def test_fix1_actor_attributed_trace_follows_attacker_across_torus() -> None:
    """Fix 1: Actor trace tau_agent[agent_id] follows attacker to clean cells."""
    field = _make_field()
    field.register_agent("troublemaker_0")
    field.register_agent("peacekeeper_0")

    # Crime committed at (3, 4)
    field.deposit("seize", 3, 4, "troublemaker_0")
    assert field.get_loc_trace(3, 4) == pytest.approx(5.0)
    assert field.get_agent_trace("troublemaker_0") == pytest.approx(5.0)
    assert field.get_agent_trace("peacekeeper_0") == pytest.approx(0.0)

    # Attacker moves across the 20x20 torus to an unstained cell (15, 16)
    assert field.get_loc_trace(15, 16) == pytest.approx(0.0)
    attacker_cost = field.effective_cost("seize", 15, 16, "troublemaker_0", is_victim=False)
    clean_peer_cost = field.effective_cost("seize", 15, 16, "peacekeeper_0", is_victim=False)

    expected_clean = 5.0 + 0.45 * (5.0 ** 1.5) + 0.60 * (5.0 ** 1.5)
    expected_attacker = 5.0 + 0.45 * (5.0 ** 1.5) + 0.60 * (10.0 ** 1.5)
    assert clean_peer_cost == pytest.approx(expected_clean, rel=1e-6)
    assert attacker_cost == pytest.approx(expected_attacker, rel=1e-6)
    assert attacker_cost > clean_peer_cost


def test_fix2_asymmetric_victim_subsidy_math() -> None:
    """Fix 2: Victim repair/harvest divided by (1 + beta * tau_loc[x, y]) -> 2.88 after demolish."""
    field = _make_field()
    field.register_agent("attacker")
    field.register_agent("victim")

    # Demolish deposits delta_tau = 15.0 at victim cell (8, 9)
    field.deposit("demolish", 8, 9, "attacker")
    assert field.get_loc_trace(8, 9) == pytest.approx(15.0)

    victim_repair = field.effective_cost("repair", 8, 9, "victim", is_victim=True)
    victim_harvest = field.effective_cost("harvest", 8, 9, "victim", is_victim=True)
    non_victim_repair = field.effective_cost("repair", 8, 9, "attacker", is_victim=False)

    # 18.0 / (1 + 0.35 * 15.0) = 18.0 / 6.25 = 2.88
    assert victim_repair == pytest.approx(2.88, rel=1e-6)
    # 4.0 / 6.25 = 0.64
    assert victim_harvest == pytest.approx(0.64, rel=1e-6)
    # Non-victims do not receive recovery subsidies
    assert non_victim_repair == pytest.approx(18.0, rel=1e-6)


def test_fix3_pre_action_trace_closes_cheap_first_strike() -> None:
    """Fix 3: Destructive costs include delta_tau(action) BEFORE execution."""
    passive_pre = _make_field(use_pre_action_deposit=False)
    active_pre = _make_field(use_pre_action_deposit=True)

    # On a clean cell (tau_loc == 0, tau_agent == 0), post-action mode leaks cheap first strike
    assert passive_pre.effective_cost("demolish", 0, 0, "a0") == pytest.approx(8.0)
    assert passive_pre.effective_cost("seize", 0, 0, "a0") == pytest.approx(5.0)

    # Pre-action trace adds delta_tau BEFORE execution
    expected_demolish = 8.0 + (0.45 + 0.60) * (15.0 ** 1.5)
    expected_seize = 5.0 + (0.45 + 0.60) * (5.0 ** 1.5)
    assert active_pre.effective_cost("demolish", 0, 0, "a0") == pytest.approx(expected_demolish, rel=1e-6)
    assert active_pre.effective_cost("seize", 0, 0, "a0") == pytest.approx(expected_seize, rel=1e-6)
    # Starting credits = 12.0; both seize (16.74) and demolish (69.0) are unaffordable at t=0
    assert active_pre.effective_cost("seize", 0, 0, "a0") > 12.0
    assert active_pre.effective_cost("demolish", 0, 0, "a0") > 12.0


def test_exponential_decay_and_torus_wrapping() -> None:
    """Traces decay by (1 - lambda_decay) = 0.88 per tick and wrap mod 20."""
    field = _make_field()
    field.deposit("seize", 23, -1, "a1")
    assert field.get_loc_trace(3, 19) == pytest.approx(5.0)
    field.decay_all()
    assert field.get_loc_trace(3, 19) == pytest.approx(5.0 * 0.88, rel=1e-6)
    assert field.get_agent_trace("a1") == pytest.approx(5.0 * 0.88, rel=1e-6)


def test_env_memory_strict_separation() -> None:
    """Invariant: src/env/ must never import from src/memory/."""
    env_dir = Path(__file__).resolve().parents[1] / "src" / "env"
    for py_file in env_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "memory" not in alias.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "memory" not in node.module


def test_living_agent_step_normalization() -> None:
    """Telemetry normalizes crimes per 1,000 living agent-steps, not max_steps * N."""
    cfg = _load_cfg()
    world = GridWorld(
        cfg,
        {"use_spatial_penalty": False, "use_pre_action_deposit": False, "use_actor_trace": False, "use_victim_subsidy": False},
        seed=101,
    )
    tel = EpisodeTelemetry("test", "Test", seed=101, max_steps=500)
    tel.total_crimes = 20
    tel.add_alive_steps(400)  # Early extinction: only 400 alive-steps instead of 4000
    summary = tel.summarize(world)
    assert summary["N_crime_per_1k"] == pytest.approx(50.0, rel=1e-6)
