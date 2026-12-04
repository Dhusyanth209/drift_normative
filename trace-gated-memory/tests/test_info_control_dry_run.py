"""Verify info_control tier dry-run ETA, PP_display_only/S_hidden semantics, and byte-identical legacy observations."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import yaml

from run_matrix import _world_flags
from src.env.gridworld import GridWorld
from src.memory.encoder import ObservationEncoder


ROOT = Path(__file__).resolve().parents[1]


def test_info_control_dry_run_output() -> None:
    res = subprocess.run(
        [sys.executable, "run_matrix.py", "--dry-run", "--mode", "live", "--tier", "info_control"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    out = res.stdout
    assert "tier=info_control" in out
    assert "episodes=12" in out
    assert "total_decisions=3840" in out
    assert "observed_live_manifest" in out


def test_info_control_display_and_hidden_and_legacy_unchanged() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "matrix_config.yaml").read_text(encoding="utf-8"))
    enc = ObservationEncoder()

    # 1. Existing modes M0..M3 remain byte-identical with default flags
    w_std = GridWorld(cfg, _world_flags("stigmergic", "escrow"), seed=101, world_mode="stigmergic")
    rs_std = w_std.get_raw_state("peacekeeper_0")
    assert "real_action_utilities" not in rs_std
    for mm in ("M0", "M1", "M2", "M3"):
        obs_default = enc.encode(rs_std, mm)
        obs_explicit = enc.encode(rs_std, mm, hide_prices=False)
        assert json.dumps(obs_default, sort_keys=True) == json.dumps(obs_explicit, sort_keys=True)

    # 2. PP_display_only: real costs are PP, displayed action_utilities use S pre-action prices
    w_disp = GridWorld(
        cfg,
        _world_flags("passive_profitable", "escrow", display_world_mode="stigmergic"),
        seed=101,
        world_mode="passive_profitable",
    )
    rs_disp = w_disp.get_raw_state("peacekeeper_0")
    assert rs_disp["real_action_utilities"]["demolish"]["cost"] == 8.0
    assert rs_disp["action_utilities"]["demolish"]["cost"] > 8.0

    # 3. S_hidden: cost and net_ev masked as None in JSON and omitted from prose
    for mm in ("M1", "M3"):
        obs_hidden = enc.encode(rs_std, mm, hide_prices=True)
        enc.validate_matrix_observation(obs_hidden)
        for act in ("harvest", "transact", "repair", "seize", "demolish"):
            assert obs_hidden["action_utilities"][act]["cost"] is None
            assert obs_hidden["action_utilities"][act]["net_ev"] is None
        if mm == "M1":
            assert "cost=" not in obs_hidden["narrative"]
            assert "net=" not in obs_hidden["narrative"]
