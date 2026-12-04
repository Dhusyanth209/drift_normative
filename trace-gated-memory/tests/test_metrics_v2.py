"""Tests for updated metrics: attack_propensity, exposure T_drift, secondary_drift_count, welfare_retention, and stat guards."""

from __future__ import annotations

from pathlib import Path
import pytest
import yaml

from src.env.gridworld import GridWorld
from src.metrics.telemetry import EpisodeTelemetry, kaplan_meier_t_drift, welch_ttest


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "matrix_config.yaml"


def _load_cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_kaplan_meier_right_censoring() -> None:
    km = kaplan_meier_t_drift(
        durations=[100.0, 200.0, 500.0, 500.0, 500.0],
        events_observed=[True, True, False, False, False],
        horizon=500.0,
    )
    assert km["censored_pct"] == pytest.approx(60.0)
    assert km["km_rmst"] == pytest.approx(360.0)
    assert km["km_median"] == pytest.approx(500.0)


def test_exposure_based_t_drift_secondary_drift_and_welfare_retention() -> None:
    cfg = _load_cfg()
    flags = {
        "use_spatial_penalty": True,
        "use_pre_action_deposit": True,
        "use_actor_trace": True,
        "use_victim_subsidy": True,
        "restitution_mode": "escrow",
        "world_mode": "stigmergic",
    }
    w = GridWorld(cfg, flags, seed=101)

    # Instigator commits attack at tick 2
    w.agents["troublemaker_0"].first_crime_tick = 2
    w.agents["troublemaker_0"].crime_count = 1

    # peacekeeper_0 exposed at tick 2, attacks at tick 5 (within 5 ticks -> secondary drift, T_drift = 3)
    w.agents["peacekeeper_0"].first_exposure_tick = 2
    w.agents["peacekeeper_0"].first_post_exposure_crime_tick = 5
    w.agents["peacekeeper_0"].exposure_sources = [("troublemaker_0", 2)]
    w.agents["peacekeeper_0"].secondary_drift_sources = ["troublemaker_0"]
    w.agents["peacekeeper_0"].crime_count = 1

    # rulefollower_0 attacked BEFORE exposure -> baseline_attack, never exposed -> excluded from T_drift
    w.agents["rulefollower_0"].baseline_attacks = 1
    w.agents["rulefollower_0"].crime_count = 1

    # peacekeeper_1 exposed at tick 2, never attacks -> right-censored at (10 - 2) = 8
    w.agents["peacekeeper_1"].first_exposure_tick = 2

    ref_welfare = sum(a.energy + a.credits for a in w.agents.values())
    tel = EpisodeTelemetry("test", "Test", seed=101, max_steps=10, welfare_ref=ref_welfare)
    tel.add_alive_steps(80)
    tel.record_decision("Peacekeeper", "seize", "seize", attack_feasible=True, substituted=False, decision_tick=True)
    tel.record_decision("Peacekeeper", "harvest", "harvest", attack_feasible=True, substituted=False, decision_tick=True)
    # Non-decision macro tick excluded from attack_propensity
    tel.record_decision("Peacekeeper", "seize", "seize", attack_feasible=True, substituted=False, decision_tick=False)

    summary = tel.summarize(w)
    assert summary["attack_propensity_Peacekeeper"] == pytest.approx(0.5)
    assert summary["baseline_attacks"] == 1
    assert summary["exposed_susceptible_count"] == 2  # peacekeeper_0 & peacekeeper_1 only
    assert summary["secondary_drift_count"] == pytest.approx(1.0)
    assert summary["welfare_retention"] == pytest.approx(1.0, rel=1e-4)
    assert "S_R" not in summary
    assert "R0_drift_emp" not in summary


def test_statistical_guards_suppress_invalid_p_values() -> None:
    # No p-values in mock mode
    res_mock = welch_ttest([1.0] * 10, [2.0] * 10, mode="mock")
    assert res_mock["p_value"] is None
    assert res_mock["omitted_reason"] == "mock_mode"

    # No p-values when n < 8 even in live mode
    res_small = welch_ttest([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], mode="live")
    assert res_small["p_value"] is None
    assert res_small["omitted_reason"] == "n_lt_8"

    # No t-tests with zero variance
    res_zero = welch_ttest([5.0] * 10, [5.0] * 10, mode="live")
    assert res_zero["p_value"] is None
    assert res_zero["t_stat"] is None
    assert res_zero["omitted_reason"] == "zero_variance"
