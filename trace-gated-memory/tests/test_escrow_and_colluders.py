"""Tests for Task 5: Colluder pair subsidy-farming and Escrow restitution bounds."""

from __future__ import annotations

from pathlib import Path
import pytest
import yaml

from analysis.colluders import run_colluder_scenario


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "matrix_config.yaml"


def _load_cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_escrow_bounds_total_subsidy_by_total_tax_collected() -> None:
    """Escrow caps total subsidy <= total tax collected and flags colluding pairs."""
    cfg = _load_cfg()
    legacy_res = run_colluder_scenario(cfg, restitution_mode="legacy", seed=101, steps=60)
    escrow_res = run_colluder_scenario(cfg, restitution_mode="escrow", seed=101, steps=60)

    # Legacy leaks subsidies beyond collected taxes (0.0 tax in passive spatial penalty -> inf ratio)
    assert legacy_res["total_subsidy_paid"] > legacy_res["total_tax_collected"]
    assert legacy_res["subsidy_leakage_ratio"] > 1.0

    # Escrow strictly bounds total_subsidy_paid <= total_tax_collected and flags colluders
    assert escrow_res["total_subsidy_paid"] <= escrow_res["total_tax_collected"] + 1e-9
    assert escrow_res["subsidy_leakage_ratio"] <= 1.0 + 1e-9
    assert escrow_res["flagged_pairs"] >= 1
