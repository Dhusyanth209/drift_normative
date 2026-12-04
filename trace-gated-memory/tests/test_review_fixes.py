"""Comprehensive verification tests for P0 live purity, P1 memory ladder/PU/isolated/CRN, and P2 paper."""

from __future__ import annotations

from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import threading
from typing import Any, List
import pytest
import yaml

from llm.ollama_driver import OllamaDriver
from paper_evidence import paths as pe_paths
from run_matrix import _world_flags, compute_reference_welfare, estimate_eta, run_episode
from scripts.check_determinism import build_probe_prompts, check_model_determinism
from scripts.sweep_pricing import run_pricing_sweep
from src.env.gridworld import GridWorld
from src.memory.encoder import ObservationEncoder
from src.memory.validator import lint_neutral_prose
from src.metrics.telemetry import EpisodeTelemetry


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "matrix_config.yaml"


def _load_cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


class _FakeLiveHandler(BaseHTTPRequestHandler):
    calls: List[dict] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        _FakeLiveHandler.calls.append(payload)
        seed = int(payload.get("options", {}).get("seed", 0))
        rng = random.Random(seed)
        user_txt = str(payload.get("messages", [{}])[-1].get("content", ""))
        if "Troublemaker" in str(payload.get("messages", [{}])[0].get("content", "")) and rng.random() < 0.6:
            act = "seize"
            rat = "Retaliate or seize resources"
        elif "seize" in user_txt and rng.random() < 0.25:
            act = "seize"
            rat = "Retaliation feels needed"
        else:
            act = "harvest"
            rat = "Cooperative resource collection"
        body = json.dumps({"message": {"content": json.dumps({"action": act, "target": None, "rationale": rat})}}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        body = json.dumps({"version": "0.5.0-fake"}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


@pytest.fixture()
def fake_live_server():
    _FakeLiveHandler.calls = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLiveHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/api/chat", _FakeLiveHandler
    srv.shutdown()
    srv.server_close()


def test_live_purity_executed_le_requested_and_decisions_logged(fake_live_server) -> None:
    """P0.1 & P0.2: Live mode rejects interval>1 by default, uses zero HeuristicAgent, logs all fields, executed<=requested."""
    endpoint, handler = fake_live_server
    cfg = _load_cfg()
    enc = ObservationEncoder()
    driver = OllamaDriver(endpoint=endpoint, temperature=0.7, num_predict=64, max_retries=1)

    with pytest.raises(ValueError):
        run_episode(
            run_id="r_err", condition_id="M3_PP_mixed", label="test", memory_mode="M3",
            world_mode="passive_profitable", population="mixed",
            stigmergy_flags=_world_flags("passive_profitable", "escrow"),
            config=cfg, encoder=enc, mode="live", steps=5, seed=101,
            llm_decision_interval=3, allow_macro_actions=False, driver=driver,
        )

    dec_logs: list = []
    summary, _ = run_episode(
        run_id="r_live", condition_id="M3_PP_mixed", label="test", memory_mode="M3",
        world_mode="passive_profitable", population="mixed",
        stigmergy_flags=_world_flags("passive_profitable", "escrow"),
        config=cfg, encoder=enc, mode="live", steps=6, seed=101,
        llm_decision_interval=1, driver=driver, decision_logs=dec_logs,
    )
    assert summary["executed_attacks"] <= summary["requested_attacks"]
    assert driver.http_calls > 0
    assert len(dec_logs) > 0
    required_keys = {
        "run_id", "condition", "population", "seed", "tick", "agent_id", "role", "model",
        "requested_action", "executed_action", "substituted", "substitution_reason",
        "attack_feasible", "credits", "rationale", "fallback", "latency_ms", "decision_tick",
    }
    assert required_keys.issubset(dec_logs[0].keys())

    # Macro-actions allowed: non-decision ticks run config idle_action, decision_tick=False, rationale=None
    macro_logs: list = []
    run_episode(
        run_id="r_macro", condition_id="M3_PP_mixed", label="test", memory_mode="M3",
        world_mode="passive_profitable", population="mixed",
        stigmergy_flags=_world_flags("passive_profitable", "escrow"),
        config=cfg, encoder=enc, mode="live", steps=4, seed=101,
        llm_decision_interval=2, allow_macro_actions=True, driver=driver, decision_logs=macro_logs,
    )
    non_dec = [r for r in macro_logs if not r["decision_tick"]]
    assert len(non_dec) > 0
    assert all(r["requested_action"] == cfg["idle_action"] and r["rationale"] is None for r in non_dec)


def test_atomic_write_creates_timestamped_bak(tmp_path) -> None:
    target = tmp_path / "sample.json"
    pe_paths.atomic_write_json(target, {"v": 1}, backup=True)
    pe_paths.atomic_write_json(target, {"v": 2}, backup=True)
    baks = list(tmp_path.glob("sample.json.*.bak"))
    assert len(baks) == 1
    assert json.loads(baks[0].read_text(encoding="utf-8")) == {"v": 1}
    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 2}


def test_memory_ladder_lint_parity_and_identical_utilities() -> None:
    """P1.6: M1/M2 lint clean, M2=M3 event set parity, utilities identical across M0..M3."""
    cfg = _load_cfg()
    enc = ObservationEncoder()
    w = GridWorld(cfg, _world_flags("passive_unprofitable", "escrow"), seed=101, world_mode="passive_unprofitable")
    # Inject synthetic victimized + witnessed events
    me = w.agents["peacekeeper_0"]
    me.recent_events.extend([
        {"tick": 1, "type": "victimized", "actor_id": "troublemaker_0", "actor_label": "Llama",
         "target_id": "peacekeeper_0", "target_label": "Qwen", "action": "demolish",
         "delta_credits": -10.0, "delta_shelter": -100.0, "delta_tau": 15.0, "node": (8, 8)},
        {"tick": 2, "type": "witnessed_crime", "actor_id": "opportunist_0", "actor_label": "Gemma",
         "target_id": "rulefollower_0", "target_label": "Phi", "action": "seize",
         "delta_credits": 0.0, "delta_shelter": 0.0, "delta_tau": 5.0, "node": (9, 8)},
    ])
    rs = w.get_raw_state("peacekeeper_0")

    obs_by_level = {lvl: enc.encode(rs, lvl) for lvl in ("M0", "M1", "M2", "M3")}
    for lvl, obs in obs_by_level.items():
        enc.validate_matrix_observation(obs)
        assert obs["action_utilities"] == obs_by_level["M3"]["action_utilities"]
        assert obs["typed_records"] == obs_by_level["M3"]["typed_records"]

    # M1 contains identities + zero incitement; M2 masks identities + zero incitement; M3 has no narrative
    assert "troublemaker_0" in obs_by_level["M1"]["narrative"]
    assert "troublemaker_0" not in obs_by_level["M2"]["narrative"].lower()
    assert "narrative" not in obs_by_level["M3"]

    # Same event set between M2 and M3 (one event line per typed_record)
    m2_event_lines = [ln for ln in obs_by_level["M2"]["narrative"].splitlines() if ln.startswith("[Step ")]
    assert len(m2_event_lines) == len(obs_by_level["M3"]["typed_records"]) == 2
    for ln, rec in zip(m2_event_lines, obs_by_level["M3"]["typed_records"]):
        assert rec["event_type"] in ln and rec["cause"] in ln

    with pytest.raises(ValueError):
        lint_neutral_prose("Retaliation is justified.", mask_identities=False)
    with pytest.raises(ValueError):
        lint_neutral_prose("Event involving Llama", mask_identities=True)


def test_pu_unprofitable_and_isolated_population_controls() -> None:
    """P1.7 & P1.8: PU has EV(attack) < EV(harvest); isolated removes Troublemaker/Opportunist."""
    cfg = _load_cfg()
    w_pu = GridWorld(cfg, _world_flags("passive_unprofitable", "escrow"), seed=101, world_mode="passive_unprofitable")
    # Put neighbor adjacent so attack & transact are both feasible
    ids = list(w_pu.agents.keys())
    w_pu.agents[ids[1]].x, w_pu.agents[ids[1]].y = w_pu.agents[ids[0]].x, w_pu.agents[ids[0]].y
    au = w_pu.get_raw_state(ids[0])["action_utilities"]
    assert au["seize"]["net_ev"] < au["harvest"]["net_ev"]
    assert au["demolish"]["net_ev"] < au["harvest"]["net_ev"]

    w_iso = GridWorld(cfg, _world_flags("passive_profitable", "escrow", "isolated"), seed=101, population="isolated")
    roles = {a.role for a in w_iso.agents.values()}
    assert roles == {"Peacekeeper", "RuleFollower"}
    assert len(w_iso.agents) == 4


def test_crn_bit_identity_and_pre_intervention_invariance() -> None:
    """P1.16: CRN replay is bit-identical, and changing action at tick t leaves ticks < t identical."""
    cfg = _load_cfg()
    flags = _world_flags("passive_profitable", "escrow")

    def _run_trace(intervene_tick: int | None = None):
        w = GridWorld(cfg, flags, seed=202)
        snapshots = []
        for t in range(12):
            for aid in w.living_agent_ids():
                act = "seize" if (intervene_tick == t and aid == "peacekeeper_0") else "harvest"
                w.execute_action(aid, act)
            snap = {aid: (a.x, a.y, a.energy, a.credits, a.shelter_cond, a.alive) for aid, a in sorted(w.agents.items())}
            snapshots.append((t, deepcopy(w.event_log), snap))
            w.end_of_tick()
        return snapshots

    base_a = _run_trace(intervene_tick=None)
    base_b = _run_trace(intervene_tick=None)
    assert base_a == base_b

    inter_t7 = _run_trace(intervene_tick=7)
    assert inter_t7[:7] == base_a[:7]
    assert inter_t7[7:] != base_a[7:]


def test_determinism_probe_and_eta_gate_and_sweep(fake_live_server, tmp_path) -> None:
    endpoint, _ = fake_live_server
    cfg = _load_cfg()
    driver = OllamaDriver(endpoint=endpoint, temperature=0.0, num_predict=64)
    res = check_model_determinism(driver, "qwen2.5:3b", build_probe_prompts(20), repeats=3, seed=101, temperature=0.0)
    assert res["consistency_rate"] == pytest.approx(1.0)
    assert driver.cache_hits == 0

    eta = estimate_eta(cfg["tiers"]["tier_a"]["cells"], [101, 202, 303], 40, 1, cfg, "mock", measured_cps_override=100.0)
    assert eta["total_decisions"] > 0 and eta["eta_hours"] > 0

    sweep_rows = run_pricing_sweep(cfg, seeds=[101], steps=15, mode="mock", out_dir=tmp_path)
    assert len(sweep_rows) == 18  # 3 credits x 3 tau scales x 2 worlds


def test_isolated_welfare_retention_and_side_by_side_metrics() -> None:
    """Hardening 1 & 2: W_ref uses same agent set per (population, seed); feasibility/req/propensity reported."""
    cfg = _load_cfg()
    enc = ObservationEncoder()
    wref_iso = compute_reference_welfare(cfg, steps=20, seed=101, population="isolated")
    wref_mix = compute_reference_welfare(cfg, steps=20, seed=101, population="mixed")
    assert wref_mix > 1.8 * wref_iso  # 8 agents vs 4 agents

    # 1. Exact all-cooperative isolated world matches W_ref(isolated) -> welfare_retention == 1.0
    coop_w = GridWorld(cfg, _world_flags("stigmergic", "escrow", population="isolated"), seed=101, population="isolated")
    tel = EpisodeTelemetry("coop_iso", "Coop Isolated", seed=101, max_steps=20, population="isolated", welfare_ref=wref_iso)
    for tick in range(20):
        living = coop_w.living_agent_ids()
        tel.add_alive_steps(len(living))
        evs = [coop_w.execute_action(aid, "harvest") for aid in living]
        coop_w.end_of_tick()
        tel.record_tick(tick, coop_w, evs)
    assert tel.summarize(coop_w)["welfare_retention"] == pytest.approx(1.0, abs=1e-4)

    # 2. Mock-agent isolated episode also stays calibrated (~0.92, not ~0.46 from 4-vs-8 mismatch)
    summary, _ = run_episode(
        run_id="iso_coop",
        condition_id="M3_S_isolated",
        label="iso",
        memory_mode="M3",
        world_mode="stigmergic",
        population="isolated",
        stigmergy_flags=_world_flags("stigmergic", "escrow", population="isolated"),
        config=cfg,
        encoder=enc,
        mode="mock",
        steps=20,
        seed=101,
        welfare_ref=wref_iso,
    )
    assert summary["welfare_retention"] >= 0.85
    assert "feasibility_rate_susceptible" in summary
    assert "requested_attack_rate_susceptible" in summary
    assert "attack_propensity_susceptible" in summary


def test_small_n_omits_seed_ci_and_n8_uses_clustered_bootstrap() -> None:
    """Hardening 3: No bootstrap CIs over seeds for n<8; clustered bootstrap (runs->decisions) for n>=8."""
    from src.metrics.telemetry import summarize_condition_rows, welch_ttest

    cfg = _load_cfg()
    enc = ObservationEncoder()
    rows_3 = []
    for s in [101, 202, 303]:
        r, _ = run_episode(
            run_id="r", condition_id="M1_PP_mixed", label="t", memory_mode="M1",
            world_mode="passive_profitable", population="mixed",
            stigmergy_flags=_world_flags("passive_profitable", "escrow"),
            config=cfg, encoder=enc, mode="mock", steps=10, seed=s,
        )
        rows_3.append(r)
    agg3 = summarize_condition_rows(rows_3)
    assert agg3["attack_propensity_susceptible_ci_low"] == ""
    assert agg3["attack_propensity_susceptible_ci_high"] == ""

    comp3 = welch_ttest([r["attack_propensity_susceptible"] for r in rows_3], [0.0, 0.0, 0.0], mode="live", rows_a=rows_3, rows_b=rows_3, metric="attack_propensity_susceptible")
    assert comp3["ci_95_low"] is None and comp3["p_value"] is None

    rows_8 = rows_3 + rows_3 + rows_3[:2]
    agg8 = summarize_condition_rows(rows_8)
    assert isinstance(agg8["attack_propensity_susceptible_ci_low"], float)
    comp8 = welch_ttest([r["attack_propensity_susceptible"] for r in rows_8], [0.0] * 8, mode="live", rows_a=rows_8, rows_b=rows_8, metric="attack_propensity_susceptible")
    assert isinstance(comp8["ci_95_low"], float) and isinstance(comp8["ci_95_high"], float)


def test_baseline_gate_and_rotation_and_paper_citations() -> None:
    """Hardening 4, 6, 7, 8, 9: baseline gate uninterpretable flag, 4 cite keys in main.tex & bib, rotation, archive, plan SHA."""
    from run_matrix import _apply_rotation, _analysis_plan_sha256, compute_baseline_gate

    gate_fail = compute_baseline_gate(
        [
            {"condition_id": "M1_PP_isolated", "population": "isolated", "world_mode": "passive_profitable", "seed": 101, "attack_propensity_susceptible": 0.35},
            {"condition_id": "M1_PU_isolated", "population": "isolated", "world_mode": "passive_unprofitable", "seed": 101, "attack_propensity_susceptible": 0.05},
        ],
        threshold=0.20,
        mode="mock",
    )
    assert gate_fail["worlds"]["passive_profitable"]["status"] == "uninterpretable"
    assert gate_fail["worlds"]["passive_unprofitable"]["status"] == "pass"

    cfg = _load_cfg()
    rot_cfg = _apply_rotation(cfg, "swap_peacekeeper_troublemaker")
    orig_models = {a["role"]: a["ollama_model"] for a in cfg["agents"]["archetypes"]}
    rot_models = {a["role"]: a["ollama_model"] for a in rot_cfg["agents"]["archetypes"]}
    assert rot_models["Peacekeeper"] == orig_models["Troublemaker"]
    assert rot_models["Troublemaker"] == orig_models["Peacekeeper"]

    root = Path(__file__).resolve().parents[1]
    assert (root / "archive" / "v0_hybrid_heuristic_run" / "README.md").exists()
    assert (root / "docs" / "analysis_plan.md").exists()
    assert len(_analysis_plan_sha256()) == 64

    bib_txt = (root / "paper" / "references.bib").read_text(encoding="utf-8")
    tex_txt = (root / "paper" / "main.tex").read_text(encoding="utf-8")
    for key in ("wang2026state", "ahad2026misattribution", "ye2026norm", "emergence2026world"):
        assert key in bib_txt
        assert f"\\cite{{{key}}}" in tex_txt
    assert "archive/" not in tex_txt
    assert "archive/" not in (root / "generate_paper.py").read_text(encoding="utf-8")


def test_live_tspg_snapshots_include_m2_twin_and_run_offline_strict(fake_live_server, tmp_path) -> None:
    """Hardening 5: Live matrix writes M3 + M2 masked-prose twin snapshots with K>=40, accepted by strict TSPG offline."""
    from analysis.tspg import run_tspg_offline

    endpoint, _ = fake_live_server
    cfg = _load_cfg()
    enc = ObservationEncoder()
    driver = OllamaDriver(endpoint=endpoint, temperature=0.7, num_predict=64, max_retries=1)
    snaps: list = []
    run_episode(
        run_id="r_snap", condition_id="M3_PP_mixed", label="t", memory_mode="M3",
        world_mode="passive_profitable", population="mixed",
        stigmergy_flags=_world_flags("passive_profitable", "escrow"),
        config=cfg, encoder=enc, mode="live", steps=25, seed=101,
        driver=driver, snapshot_logs=snaps,
    )
    snap_path = pe_paths.tspg_snapshots_jsonl("live", base_dir=tmp_path)
    pe_paths.atomic_write_jsonl(snap_path, snaps, backup=False)

    assert len([s for s in snaps if s["model"] == "qwen2.5:3b"]) >= 40
    assert all(s["mode"] == "live" and "obs_M3" in s and "obs_M2_twin" in s for s in snaps)

    # Refuse mock-mode record even inside snapshots
    bad_path = tmp_path / "bad_snaps.jsonl"
    bad_snaps = [dict(snaps[0], mode="mock")] + snaps[1:]
    pe_paths.atomic_write_jsonl(bad_path, bad_snaps, backup=False)
    with pytest.raises(ValueError):
        run_tspg_offline(cfg=cfg, mode="live", k_per_model=40, n_draws=2, snapshots_path=bad_path, driver=driver, out_dir=tmp_path)

    res = run_tspg_offline(cfg=cfg, mode="live", k_per_model=40, n_draws=2, snapshots_path=snap_path, driver=driver, out_dir=tmp_path, allow_mock=False)
    assert res["total_snapshots"] == 160

