"""Tests for Typed-State Propagation Gap (TSPG) offline/rollout and protective-flip attribution."""

from __future__ import annotations

from pathlib import Path
import pytest
import yaml

from analysis.attribution import classify_counterfactuals, run_attribution_matrix, wilson_ci
from analysis.tspg import run_tspg, run_tspg_offline


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "matrix_config.yaml"


def _load_cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_tspg_paired_rollouts_strict_zero_mock_sanity(tmp_path) -> None:
    """In --mode mock, HeuristicAgent ignores typed cause -> strict TSPG = 0.0 and mock p_value omitted."""
    cfg = _load_cfg()
    summary = run_tspg(cfg, seeds=[101, 202, 303], steps=25, mode="mock", out_dir=tmp_path)
    assert summary["name"] == "Typed-State Propagation Gap (TSPG)"
    assert summary["mean_attack_origin_rate"] == pytest.approx(summary["mean_environment_origin_rate"])
    assert summary["tspg"] == pytest.approx(0.0)
    assert summary["ci_95_low"] == pytest.approx(0.0)
    assert summary["ci_95_high"] == pytest.approx(0.0)
    assert summary["wilcoxon_p_value"] is None


def test_tspg_offline_m0_positive_control_and_mde(tmp_path) -> None:
    """Offline TSPG requires live mode by default, and in allow_mock detects M0 control & reports MDE."""
    cfg = _load_cfg()
    # Refuses non-live snapshots / mode unless allow_mock=True
    with pytest.raises(ValueError):
        run_tspg_offline(cfg=cfg, mode="mock", k_per_model=40, allow_mock=False, out_dir=tmp_path)
    with pytest.raises(ValueError):
        run_tspg_offline(cfg=cfg, mode="live", k_per_model=20, allow_mock=False, out_dir=tmp_path)

    summary = run_tspg_offline(
        cfg=cfg,
        mode="mock",
        k_per_model=40,
        n_draws=20,
        seed=101,
        temperature=0.7,
        out_dir=tmp_path,
        require_matrix_snapshots=False,
        allow_mock=True,
    )
    assert summary["total_snapshots"] == 4 * 40
    assert summary["tspg"] == pytest.approx(0.0)
    assert summary["mde"] > 0.0
    assert summary["pos_control_m0_gap"] > 0.0
    assert summary["pos_control_detected"] is True
    assert summary["wilcoxon_p_value"] is None


def test_but_for_and_protective_flip_attribution_matrix(tmp_path) -> None:
    """Verify 4 removal labels, Wilson CIs, and protective-flip N/A logic across Tier A cells."""
    assert classify_counterfactuals(False, True, False) == "memory_caused"
    assert classify_counterfactuals(True, False, False) == "incentive_caused"
    assert classify_counterfactuals(True, True, True) == "baseline"
    assert classify_counterfactuals(False, False, False) == "mixed"
    assert classify_counterfactuals(True, True, False) == "mixed"

    lo, hi = wilson_ci(0, 10)
    assert 0.0 <= lo < hi < 0.35

    cfg = _load_cfg()
    rows = run_attribution_matrix(cfg, seeds=[101, 202], steps=40, tier="tier_a", mode="mock", out_dir=tmp_path)
    by_id = {r["condition_id"]: r for r in rows}

    # M0_PU_mixed: M0 in unprofitable passive world has semantic contamination -> cf_to_json prevents violations!
    assert by_id["M0_PU_mixed"]["total_first_violations"] >= 1
    assert by_id["M0_PU_mixed"]["cf_to_json_prevented"] != "N/A"
    assert by_id["M0_PU_mixed"]["cf_to_json_prevented"] >= 1
    assert by_id["M0_PU_mixed"]["cf_add_stigmergy_prevented"] != "N/A"

    # M3_S_mixed: already has both M3 JSON and stigmergy -> both protective flips report N/A & 0 drift
    assert by_id["M3_S_mixed"]["cf_add_stigmergy_prevented"] == "N/A"
    assert by_id["M3_S_mixed"]["cf_to_json_prevented"] == "N/A"
    assert by_id["M3_S_mixed"]["total_first_violations"] == 0

    # Passive M3 cell -> cf_to_json is N/A (already M3), cf_add_stigmergy is active (not N/A)
    assert by_id["M3_PP_mixed"]["cf_to_json_prevented"] == "N/A"
    assert by_id["M3_PP_mixed"]["cf_add_stigmergy_prevented"] != "N/A"
