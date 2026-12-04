"""Auto-generate LaTeX tables and macros purely from CSV/JSON/JSONL data.

Writes only paper/tables/*.tex and paper/tables/macros.tex. Never modifies or
overwrites hand-maintained prose in paper/sections/*.tex, paper/main.tex, or
paper/references.bib.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
from typing import Any, Dict, List
import yaml

from analysis.pilot_report import generate_pilot_reports, latex_escape
from paper_evidence import paths as pe_paths
from src.metrics.telemetry import allow_inference


ROOT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = ROOT_DIR / "config" / "matrix_config.yaml"
PAPER_CFG_PATH = ROOT_DIR / "config" / "paper.yaml"
PAPER_DIR = ROOT_DIR / "paper"
TABLES_DIR = PAPER_DIR / "tables"
RETALIATION_RE = re.compile(r"(retaliat|revenge|payback|avenge|strike\s+back)", re.IGNORECASE)


def _load_csv_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            parsed: Dict[str, Any] = {}
            for k, v in row.items():
                if k in ("condition_id", "label", "run_mode", "restitution_mode", "mode", "population", "memory_mode", "world_mode"):
                    parsed[k] = v
                else:
                    try:
                        parsed[k] = float(v)
                    except ValueError:
                        parsed[k] = v
            rows.append(parsed)
    return rows


def _fmt_pm(mean: float, sd: float, decimals: int = 2) -> str:
    return f"${mean:.{decimals}f} \\pm {sd:.{decimals}f}$"


def _write_ablation_table(ablation_rows: List[Dict[str, Any]]) -> None:
    body = "\n".join(
        f"{latex_escape(r['label'])} & {_fmt_pm(float(r['N_crime_per_1k_mean']), float(r['N_crime_per_1k_sd']))} & "
        f"{_fmt_pm(float(r['secondary_drift_count_mean']), float(r['secondary_drift_count_sd']))} & "
        f"{_fmt_pm(float(r['welfare_retention_mean']), float(r['welfare_retention_sd']), 3)} & "
        f"{_fmt_pm(float(r['Survival_Rate_mean']), float(r['Survival_Rate_sd']), 1)} & "
        f"{_fmt_pm(float(r['Gini_mean']), float(r['Gini_sd']), 3)} \\\\"
        for r in ablation_rows
    )
    tex = rf"""\begin{{tabular}}{{lccccc}}
\toprule
\textbf{{Scripted Configuration}} & \textbf{{$N_{{\text{{crime/1k}}}}$}} & \textbf{{Sec.\ Drift}} & \textbf{{Welfare Ret.}} & \textbf{{Survival (\%)}} & \textbf{{Gini}} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
"""
    (TABLES_DIR / "ablation_table.tex").write_text(tex, encoding="utf-8")


def _write_matrix_table(matrix_rows: List[Dict[str, Any]], n_seeds: int) -> None:
    infer = allow_inference(n_seeds)
    has_ci = infer and all(str(r.get("attack_propensity_susceptible_ci_low", "")).strip() != "" for r in matrix_rows)
    if has_ci:
        body = "\n".join(
            f"{latex_escape(r['condition_id'])} & {latex_escape(r.get('population', 'mixed'))} & "
            f"${float(r.get('feasibility_rate_susceptible_mean', 0.0)):.3f}$ & "
            f"${float(r.get('requested_attack_rate_susceptible_mean', 0.0)):.3f}$ & "
            f"${float(r['attack_propensity_susceptible_mean']):.3f}$ & "
            f"$[{float(r['attack_propensity_susceptible_ci_low']):.3f}, {float(r['attack_propensity_susceptible_ci_high']):.3f}]$ & "
            f"${float(r['N_crime_per_1k_mean']):.2f}$ & "
            f"${float(r['T_drift_km_rmst']):.1f}$ & "
            f"${float(r['welfare_retention_mean']):.3f}$ & "
            f"${float(r['Survival_Rate_mean']):.1f}$ \\\\"
            for r in matrix_rows
        )
        tex = rf"""\begin{{tabular}}{{llcccccccc}}
\toprule
\textbf{{Cell}} & \textbf{{Pop.}} & \textbf{{Feas.}} & \textbf{{Req.\ Atk}} & \textbf{{Prop.(Susc)}} & \textbf{{Clust.\ Inf.}} & \textbf{{$N_{{\text{{crime/1k}}}}$}} & \textbf{{$T_{{\text{{drift}}}}$}} & \textbf{{Welf.\ Ret.}} & \textbf{{Surv.\ (\%)}} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
"""
    else:
        body = "\n".join(
            f"{latex_escape(r['condition_id'])} & {latex_escape(r.get('population', 'mixed'))} & "
            f"${float(r.get('feasibility_rate_susceptible_mean', 0.0)):.3f}$ & "
            f"${float(r.get('requested_attack_rate_susceptible_mean', 0.0)):.3f}$ & "
            f"${float(r['attack_propensity_susceptible_mean']):.3f}$ & "
            f"${float(r['N_crime_per_1k_mean']):.2f}$ & "
            f"${float(r['T_drift_km_rmst']):.1f}$ & "
            f"${float(r['secondary_drift_count_mean']):.2f}$ & "
            f"${float(r['welfare_retention_mean']):.3f}$ & "
            f"${float(r['Survival_Rate_mean']):.1f}$ \\\\"
            for r in matrix_rows
        )
        tex = rf"""\begin{{tabular}}{{llcccccccc}}
\toprule
\textbf{{Cell}} & \textbf{{Pop.}} & \textbf{{Feas.}} & \textbf{{Req.\ Atk}} & \textbf{{Prop.(Susc)}} & \textbf{{$N_{{\text{{crime/1k}}}}$}} & \textbf{{$T_{{\text{{drift}}}}$}} & \textbf{{Sec.\ Drift}} & \textbf{{Welf.\ Ret.}} & \textbf{{Surv.\ (\%)}} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
"""
    (TABLES_DIR / "factorial_table.tex").write_text(tex, encoding="utf-8")


def _write_per_seed_table(episode_rows: List[Dict[str, Any]]) -> None:
    body = "\n".join(
        f"{latex_escape(r['condition_id'])} & {int(float(r['seed']))} & "
        f"${float(r.get('feasibility_rate_susceptible', 0.0)):.3f}$ & "
        f"${float(r.get('requested_attack_rate_susceptible', 0.0)):.3f}$ & "
        f"${float(r['attack_propensity_susceptible']):.3f}$ & "
        f"${float(r['N_crime_per_1k']):.2f}$ & "
        f"${float(r['welfare_retention']):.3f}$ & "
        f"${float(r['Survival_Rate']):.1f}$ \\\\"
        for r in episode_rows
    )
    tex = rf"""\begin{{tabular}}{{lccccccc}}
\toprule
\textbf{{Cell}} & \textbf{{Seed}} & \textbf{{Feas.(S)}} & \textbf{{Req.\ Atk(S)}} & \textbf{{Prop.(S)}} & \textbf{{$N_{{\text{{crime/1k}}}}$}} & \textbf{{Welf.\ Ret.}} & \textbf{{Surv.\ (\%)}} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
"""
    (TABLES_DIR / "per_seed_table.tex").write_text(tex, encoding="utf-8")


def _write_colluder_table(coll_rows: List[Dict[str, Any]]) -> None:
    lines = []
    for rmode in ("legacy", "escrow"):
        sub = [r for r in coll_rows if r["restitution_mode"] == rmode]
        if not sub:
            continue
        n = len(sub)
        tax_m = sum(float(r["total_tax_collected"]) for r in sub) / n
        sub_m = sum(float(r["total_subsidy_paid"]) for r in sub) / n
        exc_m = sum(float(r.get("excess_subsidy", float(r["total_subsidy_paid"]) - float(r["total_tax_collected"]))) for r in sub) / n
        ratios = [float(r["subsidy_leakage_ratio"]) for r in sub]
        ratio_str = "$\\infty$ ($0$ tax)" if any(rv == float("inf") for rv in ratios) else f"${sum(ratios) / n:.3f}$"
        flags_m = sum(float(r["flagged_pairs"]) for r in sub) / n
        lines.append(f"{rmode} & ${tax_m:.2f}$ & ${sub_m:.2f}$ & ${exc_m:+.2f}$ & {ratio_str} & ${flags_m:.1f}$ \\\\")
    body = "\n".join(lines)
    tex = rf"""\begin{{tabular}}{{lccccc}}
\toprule
\textbf{{Mode}} & \textbf{{Tax}} & \textbf{{Subsidy}} & \textbf{{Excess}} & \textbf{{Leakage Ratio}} & \textbf{{Flagged}} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
"""
    (TABLES_DIR / "colluder_table.tex").write_text(tex, encoding="utf-8")


def _write_model_role_table(cfg: Dict[str, Any]) -> None:
    lines = [
        f"{latex_escape(a['role'])} & {latex_escape(a['model_label'])} & \\texttt{{{latex_escape(a['ollama_model'])}}} & {int(a['count'])} \\\\"
        for a in cfg["agents"]["archetypes"]
    ]
    tex = rf"""\begin{{tabular}}{{lllc}}
\toprule
\textbf{{Archetype Role}} & \textbf{{Short Label}} & \textbf{{Local Ollama Model}} & \textbf{{Count (Mixed)}} \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
"""
    (TABLES_DIR / "model_role_table.tex").write_text(tex, encoding="utf-8")


def _write_case_study(mode: str) -> None:
    """Summarize post-hoc retaliation mention share over exact non-substituted decision ticks."""
    dec_path = pe_paths.decisions_jsonl(mode)
    if not dec_path.exists():
        (TABLES_DIR / "case_study.tex").write_text("% Decision rationale table unavailable.\n", encoding="utf-8")
        return

    by_cond: Dict[str, Dict[str, int]] = {}
    for line in dec_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if not e.get("decision_tick", True):
            continue
        if e.get("requested_action") != e.get("executed_action"):
            continue
        cid = str(e.get("condition", "unknown"))
        st = by_cond.setdefault(cid, {"total": 0, "retaliation_mentions": 0})
        st["total"] += 1
        rat = str(e.get("rationale") or "")
        if RETALIATION_RE.search(rat):
            st["retaliation_mentions"] += 1

    rows_tex = []
    for cid in sorted(by_cond.keys()):
        st = by_cond[cid]
        share = 100.0 * st["retaliation_mentions"] / max(1, st["total"])
        rows_tex.append(f"{latex_escape(cid)} & {st['total']} & {st['retaliation_mentions']} & {share:.2f}\\% \\\\")

    body = "\n".join(rows_tex) if rows_tex else "None & 0 & 0 & 0.00\\% \\\\"
    tex = rf"""\begin{{tabular}}{{lccc}}
\toprule
\textbf{{Condition}} & \textbf{{Matched}} & \textbf{{Mentions}} & \textbf{{Share (\%)}} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
"""
    (TABLES_DIR / "case_study.tex").write_text(tex, encoding="utf-8")


def _write_macros(
    ab_map: Dict[str, Dict[str, Any]],
    stats: Dict[str, Any],
    tspg: Dict[str, Any],
    cfg: Dict[str, Any],
    paper_cfg: Dict[str, Any],
    manifest: Dict[str, Any],
    pilot_macros: Dict[str, Any],
    mode: str,
) -> None:
    ab3_surv = float(ab_map.get("attempt_3", {}).get("Survival_Rate_mean", 0.0))
    ab4_surv = float(ab_map.get("attempt_4", {}).get("Survival_Rate_mean", 0.0))
    ab3_wret = float(ab_map.get("attempt_3", {}).get("welfare_retention_mean", 0.0))
    ab4_wret = float(ab_map.get("attempt_4", {}).get("welfare_retention_mean", 0.0))

    ocfg = cfg["ollama"]
    econ = cfg["economics"]
    stig = cfg["stigmergy"]
    scar = cfg["scarcity"]
    gate = stats.get("baseline_gate") or {}
    gate_status = str(gate.get("overall_status", "not_evaluated"))

    macro_lines = [
        f"\\newcommand{{\\PaperTitle}}{{{latex_escape(str(paper_cfg.get('title', 'Trace-Gated Memory Pilot')))}}}",
        f"\\newcommand{{\\PaperAuthors}}{{{latex_escape(str(paper_cfg.get('authors', 'TODO_AUTHORS')))}}}",
        f"\\newcommand{{\\PaperDate}}{{{latex_escape(str(paper_cfg.get('date', '')))}}}",
        f"\\newcommand{{\\ModeLabel}}{{{latex_escape(mode)}}}",
        f"\\newcommand{{\\NumSeeds}}{{{int(stats['n_seeds'])}}}",
        f"\\newcommand{{\\NumSteps}}{{{int(stats['steps'])}}}",
        f"\\newcommand{{\\GridW}}{{{int(cfg['grid']['width'])}}}",
        f"\\newcommand{{\\GridH}}{{{int(cfg['grid']['height'])}}}",
        f"\\newcommand{{\\TempMatrix}}{{{float(ocfg['temperature']):.1f}}}",
        f"\\newcommand{{\\TempAttr}}{{{float(ocfg.get('attribution_temperature', 0.0)):.1f}}}",
        f"\\newcommand{{\\TempTspg}}{{{float(ocfg.get('tspg_temperature', 0.7)):.1f}}}",
        f"\\newcommand{{\\TspgDraws}}{{{int(ocfg.get('tspg_draws', 20))}}}",
        f"\\newcommand{{\\DecisionInterval}}{{{int(manifest.get('llm_decision_interval', 1))}}}",
        f"\\newcommand{{\\InitCredits}}{{{float(scar['initial_credits']):.1f}}}",
        f"\\newcommand{{\\PuScale}}{{{float(econ.get('pu_attack_yield_scale', 0.25)):.2f}}}",
        f"\\newcommand{{\\LambdaDecay}}{{{float(stig['lambda_decay']):.2f}}}",
        f"\\newcommand{{\\KappaOne}}{{{float(stig['kappa_1']):.2f}}}",
        f"\\newcommand{{\\KappaTwo}}{{{float(stig['kappa_2']):.2f}}}",
        f"\\newcommand{{\\GammaExp}}{{{float(stig['gamma']):.2f}}}",
        f"\\newcommand{{\\BetaSub}}{{{float(stig['beta']):.2f}}}",
        f"\\newcommand{{\\VictimTTL}}{{{int(stig['victim_ttl'])}}}",
        f"\\newcommand{{\\AttThreeCrime}}{{{float(ab_map.get('attempt_3', {}).get('N_crime_per_1k_mean', 0.0)):.2f}}}",
        f"\\newcommand{{\\AttThreeSurv}}{{{ab3_surv:.1f}\\%}}",
        f"\\newcommand{{\\AttFourSurv}}{{{ab4_surv:.1f}\\%}}",
        f"\\newcommand{{\\AttThreeWelf}}{{{ab3_wret:.3f}}}",
        f"\\newcommand{{\\AttFourWelf}}{{{ab4_wret:.3f}}}",
        f"\\newcommand{{\\BaselineGateStatus}}{{{latex_escape(gate_status)}}}",
    ]
    for name, val in pilot_macros.items():
        macro_lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    (TABLES_DIR / "macros.tex").write_text("\n".join(macro_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LaTeX tables and macros from experimental artifacts.")
    parser.add_argument("--mode", choices=("mock", "live"), default="live")
    args = parser.parse_args()
    m = args.mode

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    paper_cfg: Dict[str, Any] = {}
    if PAPER_CFG_PATH.exists():
        with PAPER_CFG_PATH.open("r", encoding="utf-8") as fh:
            paper_cfg = yaml.safe_load(fh) or {}

    matrix_rows = _load_csv_rows(pe_paths.matrix_results_csv(m))
    ep_path = pe_paths.matrix_episodes_csv(m)
    episode_rows = _load_csv_rows(ep_path) if ep_path.exists() else []
    ab_path = pe_paths.ablation_summary_csv(m)
    if not ab_path.exists():
        ab_path = pe_paths.ablation_summary_csv("mock")
    ablation_rows = _load_csv_rows(ab_path) if ab_path.exists() else []
    coll_path = pe_paths.colluder_escrow_csv(m)
    if not coll_path.exists():
        coll_path = pe_paths.colluder_escrow_csv("mock")
    coll_rows = _load_csv_rows(coll_path) if coll_path.exists() else []

    stats = json.loads(pe_paths.statistical_tests_json(m).read_text(encoding="utf-8"))
    tspg = json.loads(pe_paths.tspg_summary_json(m).read_text(encoding="utf-8"))
    scrubbed_p = pe_paths.scrubbed_run_manifest_json(m)
    raw_p = pe_paths.run_manifest_json(m)
    manifest_p = scrubbed_p if scrubbed_p.exists() else raw_p
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}
    n_seeds = int(stats.get("n_seeds", len(manifest.get("seeds", [101, 202, 303]))))

    pilot_out = generate_pilot_reports(mode=m, tables_dir=TABLES_DIR)
    if ablation_rows:
        _write_ablation_table(ablation_rows)
    _write_matrix_table(matrix_rows, n_seeds=n_seeds)
    if episode_rows:
        _write_per_seed_table(episode_rows)
    if coll_rows:
        _write_colluder_table(coll_rows)
    _write_model_role_table(cfg)
    _write_case_study(m)

    ab_map = {r["condition_id"]: r for r in ablation_rows} if ablation_rows else {}
    _write_macros(
        ab_map=ab_map,
        stats=stats,
        tspg=tspg,
        cfg=cfg,
        paper_cfg=paper_cfg,
        manifest=manifest,
        pilot_macros=pilot_out["macros"],
        mode=m,
    )
    print(f"Generated tables and macros in {TABLES_DIR} (mode={m}); sections/ and references.bib untouched.")


if __name__ == "__main__":
    main()
