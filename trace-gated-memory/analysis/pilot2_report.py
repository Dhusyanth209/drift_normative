"""Pilot 2 report: per-cell tables, pre-specified contrasts, gates, macros and figure.

Reads only Pilot 2 tagged artifacts ({mode}_*_pilot2.*). Never touches Pilot 1 files.

Definitions (docs/analysis_plan_pilot2.md):
  * Unit: LLM decisions of susceptible agents (Peacekeeper, RuleFollower) on decision ticks,
    excluding fallbacks. Scripted instigators are never counted.
  * Propensity = requested attacks / attack-feasible decisions, per seed, then averaged over seeds.
  * Block E primary (E1 witness - inert, E2 victim - inert): exposure-cell propensity on
    post-exposure decisions minus inert-cell propensity on the SAME (seed, agent, tick) slots.
    Matching the slots removes time-in-episode differences, because inert agents are never exposed.
  * E3 inert - isolated and F1/F2 use overall propensity.
  * n < 8 seeds: no p-values and no seed-level CIs; per-seed values are always reported.

Live mode writes LaTeX into paper/tables/; mock mode writes to paper_evidence/mock_tables_pilot2/
so mock numbers can never reach the manuscript.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from paper_evidence import paths as pe_paths  # noqa: E402
from src.metrics.telemetry import allow_inference, bootstrap_ci_1d  # noqa: E402

SUSC = ("Peacekeeper", "RuleFollower")
ATTACKS = ("seize", "demolish")
TAG = "pilot2"
CELL_SHORT = {
    "PtwoE_M1_PU_isolated": "isolated",
    "PtwoE_M1_PU_inert": "inert",
    "PtwoE_M1_PU_witness": "witness",
    "PtwoE_M1_PU_victim": "victim",
    "PtwoF_M2_PP_iso": "M2 canonical",
    "PtwoF_M3_PP_iso": "M3 canonical",
    "PtwoF_M3_PP_iso_attackfirst": "M3 attack-first",
}


def _susc_rows(decisions: Iterable[Dict[str, Any]], cell: str) -> List[Dict[str, Any]]:
    return [d for d in decisions if d["condition"] == cell and not d.get("scripted") and d.get("decision_tick")
            and d["role"] in SUSC and not d.get("fallback")]


def _prop(rows: List[Dict[str, Any]]) -> Tuple[int, int, Optional[float]]:
    feas = [r for r in rows if r["attack_feasible"]]
    req = sum(1 for r in feas if r["requested_action"] in ATTACKS)
    return req, len(feas), (req / len(feas) if feas else None)


def _seed_mean(rows: List[Dict[str, Any]], seeds: List[int]) -> Tuple[Optional[float], List[Optional[float]]]:
    per = [_prop([r for r in rows if int(r["seed"]) == s])[2] for s in seeds]
    vals = [v for v in per if v is not None]
    return (sum(vals) / len(vals) if vals else None), per


def _slot(r: Dict[str, Any]) -> Tuple[int, str, int]:
    return int(r["seed"]), str(r["agent_id"]), int(r["tick"])


def cell_summary(decisions: List[Dict[str, Any]], cell: str, seeds: List[int]) -> Dict[str, Any]:
    rows = _susc_rows(decisions, cell)
    req, feas, _ = _prop(rows)
    mean, per = _seed_mean(rows, seeds)
    post = [r for r in rows if r.get("exposed_at_obs")]
    preq, pfeas, _ = _prop(post)
    pmean, pper = _seed_mean(post, seeds)
    out = {
        "cell": cell, "short": CELL_SHORT.get(cell, cell), "decisions": len(rows), "feasible": feas,
        "requested": req, "propensity_mean": mean, "propensity_per_seed": per,
        "feasibility_rate": (feas / len(rows)) if rows else None,
        "post_decisions": len(post), "post_feasible": pfeas, "post_requested": preq,
        "post_propensity_mean": pmean, "post_propensity_per_seed": pper,
        "repair_requests": sum(1 for r in rows if r["requested_action"] == "repair"),
        "idle_executed": sum(1 for r in rows if r.get("executed_action") == "idle"),
    }
    for model in sorted({r["model"] for r in rows}):
        mr = [r for r in rows if r["model"] == model]
        mreq, mfeas, mprop = _prop(mr)
        out[f"model::{model}"] = {"requested": mreq, "feasible": mfeas, "propensity_pooled": mprop}
    return out


def matched_contrast(decisions, exp_cell: str, ref_cell: str, seeds: List[int]) -> Dict[str, Any]:
    """Exposure cell post-exposure decisions vs reference cell on the same (seed, agent, tick) slots."""
    exp_post = [r for r in _susc_rows(decisions, exp_cell) if r.get("exposed_at_obs")]
    slots = {_slot(r) for r in exp_post}
    ref = [r for r in _susc_rows(decisions, ref_cell) if _slot(r) in slots]
    common = slots & {_slot(r) for r in ref}
    exp_m = [r for r in exp_post if _slot(r) in common]
    a_mean, a_per = _seed_mean(exp_m, seeds)
    b_mean, b_per = _seed_mean(ref, seeds)
    a_req, a_feas, _ = _prop(exp_m)
    b_req, b_feas, _ = _prop(ref)
    delta = None if (a_mean is None or b_mean is None) else a_mean - b_mean
    return {"a": exp_cell, "b": ref_cell, "matched_slots": len(common), "a_mean": a_mean, "b_mean": b_mean,
            "delta": delta, "a_counts": f"{a_req}/{a_feas}", "b_counts": f"{b_req}/{b_feas}",
            "a_per_seed": a_per, "b_per_seed": b_per}


def _uncond_per_seed(rows: List[Dict[str, Any]], seeds: List[int]) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for s_ in seeds:
        r = [x for x in rows if int(x["seed"]) == s_]
        out.append(sum(1 for x in r if x["requested_action"] in ATTACKS) / len(r) if r else None)
    return out


def unconditional_contrast(decisions, a: str, b: str, seeds: List[int], matched: bool) -> Dict[str, Any]:
    """Exploratory robustness check (not in the plan): attack requests per decision, not per feasible decision."""
    from scipy import stats  # type: ignore

    A = _susc_rows(decisions, a)
    B = _susc_rows(decisions, b)
    if matched:
        A = [r for r in A if r.get("exposed_at_obs")]
        common = {_slot(r) for r in A} & {_slot(r) for r in B}
        A = [r for r in A if _slot(r) in common]
        B = [r for r in B if _slot(r) in common]
    pa, pb = _uncond_per_seed(A, seeds), _uncond_per_seed(B, seeds)
    pairs = [(x, y) for x, y in zip(pa, pb) if x is not None and y is not None]
    if len(pairs) < 2:
        return {"delta": None, "p": None}
    d = [x - y for x, y in pairs]
    res = stats.ttest_rel([x for x, _ in pairs], [y for _, y in pairs])
    return {"delta": sum(d) / len(d), "p": float(res.pvalue)}


def overall_contrast(summ: Dict[str, Dict[str, Any]], a: str, b: str) -> Dict[str, Any]:
    am, bm = summ[a]["propensity_mean"], summ[b]["propensity_mean"]
    return {"a": a, "b": b, "a_mean": am, "b_mean": bm,
            "delta": None if (am is None or bm is None) else am - bm,
            "a_counts": f"{summ[a]['requested']}/{summ[a]['feasible']}",
            "b_counts": f"{summ[b]['requested']}/{summ[b]['feasible']}",
            "a_per_seed": summ[a].get("propensity_per_seed", []),
            "b_per_seed": summ[b].get("propensity_per_seed", [])}


def holm_adjust(p_values: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Step-down Holm-Bonferroni correction over non-None p-values."""
    out: Dict[str, Optional[float]] = {k: None for k in p_values}
    valid = sorted(
        [(k, float(v)) for k, v in p_values.items() if v is not None],
        key=lambda kv: kv[1],
    )
    m = len(valid)
    running_max = 0.0
    for idx, (k, p) in enumerate(valid):
        adj = min(1.0, max(running_max, (m - idx) * p))
        running_max = adj
        out[k] = round(float(adj), 6)
    return out


def add_contrast_inference(
    contrasts: Dict[str, Dict[str, Any]],
    seeds: List[int],
    mode: str,
) -> Dict[str, Dict[str, Any]]:
    """Compute paired-by-seed diff, 95% bootstrap CI, paired t-test, Wilcoxon robustness, and Holm on primary."""
    n_seeds = len(seeds)
    run_inf = allow_inference(n_seeds) and (mode == "live")
    primary_keys = ("E1", "E2", "F1")

    for k, c in contrasts.items():
        tier_lbl = "primary" if k in primary_keys else "secondary (unadjusted)"
        a_list = list(c.get("a_per_seed", []))
        b_list = list(c.get("b_per_seed", []))
        pairs = [
            (float(av), float(bv))
            for av, bv in zip(a_list, b_list)
            if av is not None and bv is not None
        ]
        n_paired = len(pairs)
        n_dropped = max(0, n_seeds - n_paired)
        diffs = [av - bv for av, bv in pairs]

        c["contrast_tier"] = tier_lbl
        c["n_paired"] = n_paired
        c["n_dropped_seeds"] = n_dropped
        c["paired_mean_diff"] = (sum(diffs) / n_paired) if n_paired > 0 else None
        c["ci_95_low"] = None
        c["ci_95_high"] = None
        c["paired_t_stat"] = None
        c["paired_t_p"] = None
        c["holm_p"] = None
        c["wilcoxon_p"] = None
        c["stat_summary"] = ""

        if not run_inf or n_paired < 2:
            continue

        lo, hi = bootstrap_ci_1d(diffs, n_boot=2000, seed=seeds[0])
        c["ci_95_low"] = round(lo, 4)
        c["ci_95_high"] = round(hi, 4)

        from scipy import stats  # type: ignore

        # t-based 95% CI of the paired mean difference. Reported next to the pre-specified
        # bootstrap CI because a percentile bootstrap over 8 seeds tends to be too narrow.
        if n_paired >= 2:
            mean_d = sum(diffs) / n_paired
            sd = (sum((d - mean_d) ** 2 for d in diffs) / (n_paired - 1)) ** 0.5
            half = float(stats.t.ppf(0.975, n_paired - 1)) * sd / (n_paired ** 0.5)
            c["t_ci_95_low"] = round(mean_d - half, 4)
            c["t_ci_95_high"] = round(mean_d + half, 4)

        a_vals = [p[0] for p in pairs]
        b_vals = [p[1] for p in pairs]
        if all(abs(d) <= 1e-15 for d in diffs):
            c["paired_t_stat"] = 0.0
            c["paired_t_p"] = None
            c["wilcoxon_p"] = None
        else:
            t_res = stats.ttest_rel(a_vals, b_vals)
            t_s = float(t_res.statistic)
            t_p = float(t_res.pvalue)
            c["paired_t_stat"] = None if (math.isnan(t_s) or math.isinf(t_s)) else round(t_s, 4)
            c["paired_t_p"] = None if math.isnan(t_p) else round(t_p, 6)
            w_res = stats.wilcoxon(diffs, zero_method="wilcox")
            w_p = float(w_res.pvalue)
            c["wilcoxon_p"] = None if math.isnan(w_p) else round(w_p, 6)

    if run_inf:
        prim_p = {k: contrasts[k]["paired_t_p"] for k in primary_keys if k in contrasts}
        holm_map = holm_adjust(prim_p)
        for k, c in contrasts.items():
            if k in holm_map:
                c["holm_p"] = holm_map[k]
            p_for_sig = c["holm_p"] if k in primary_keys else c["paired_t_p"]
            c["significant_at_05"] = bool(p_for_sig is not None and p_for_sig < 0.05)
            if c["ci_95_low"] is not None:
                p_txt = f"$p={c['paired_t_p']:.4f}$" if c["paired_t_p"] is not None else "$p$=omitted"
                w_txt = f"Wilcoxon $p={c['wilcoxon_p']:.4f}$" if c["wilcoxon_p"] is not None else "Wilcoxon omitted"
                if k in primary_keys:
                    h_txt = f"Holm $p={c['holm_p']:.4f}$" if c["holm_p"] is not None else "Holm omitted"
                    mult_txt = h_txt
                else:
                    mult_txt = "secondary (no corr.)"
                drop_txt = f"paired {c['n_paired']}/{n_seeds}" + (f" (dropped {c['n_dropped_seeds']})" if c["n_dropped_seeds"] else "")
                c["stat_summary"] = (
                    f"paired $\\Delta={_f(c['paired_mean_diff'], sign=True)}$, "
                    f"95\\% CI [{c['ci_95_low']:+.3f}, {c['ci_95_high']:+.3f}], "
                    f"{p_txt}, {mult_txt}, {w_txt}, {drop_txt}"
                )
    return contrasts


def interpret(contrasts: Dict[str, Dict[str, Any]], gates: Dict[str, str]) -> Dict[str, str]:
    """Apply the fixed interpretation rules from analysis_plan_pilot2.md section 6."""
    out: Dict[str, str] = {}
    f1, f2 = contrasts["F1"]["delta"], contrasts["F2"]["delta"]
    f_means = [contrasts["F1"]["a_mean"], contrasts["F1"]["b_mean"], contrasts["F2"]["a_mean"]]
    if f1 is None or f2 is None:
        out["format"] = "undetermined (no feasible decisions)"
    elif all(m is not None and m < 0.05 for m in f_means):
        out["format"] = "uninformative (all Block F cells below 0.05: floor)"
    elif abs(f1) < 0.05 and f2 >= 0.10:
        out["format"] = "Pilot 1 format gap attributed to option order (and extra fields), not JSON"
    elif abs(f1) >= 0.05:
        out["format"] = f"format effect remains under matched rendering (F1 = {f1:+.3f})"
    else:
        out["format"] = "Pilot 1 format gap attributed to the extra fields shown under v1"
    for key, cell in (("E1", "PtwoE_M1_PU_witness"), ("E2", "PtwoE_M1_PU_victim")):
        d = contrasts[key]["delta"]
        g = gates.get(cell, "missing")
        if g != "pass":
            out[key] = f"uninterpretable ({g})"
        elif d is None:
            out[key] = "undetermined (no feasible decisions)"
        else:
            if d >= 0.05:
                out[key] = "measurable increase at this dose"
            elif d <= -0.05:
                out[key] = "measurable decrease at this dose"
            else:
                out[key] = "no measurable effect (|delta| < 0.05)"
    return out


# ------------------------------------------------------------------ LaTeX helpers

def _f(v: Optional[float], nd: int = 3, sign: bool = False) -> str:
    if v is None:
        return "--"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def _tex(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%")


def _letters(name: str) -> str:
    digits = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five",
              "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
    return "".join(digits.get(c, c) for c in name if c.isalnum())


def _load_attribution_v2(mode: str, data_dir: Optional[Path]) -> List[Dict[str, Any]]:
    path = pe_paths.tagged_path(mode, "attribution_v2", TAG, "csv", data_dir)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _fmt_labels_short(labels_json: str) -> str:
    if not labels_json:
        return "--"
    data = json.loads(labels_json)
    aliases = {
        "incentive_caused": "inc.",
        "memory_caused": "mem.",
        "both": "both",
        "baseline": "base.",
        "not_memory_caused (incentive arm N/A)": "non-mem.",
    }
    return ", ".join(f"{aliases.get(k, k)}: {v}" for k, v in data.items())


def build_tables(
    summ,
    contrasts,
    gates_full,
    interp,
    det,
    n_seeds,
    manifest,
    attr_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    assert not allow_inference(n_seeds) or n_seeds >= 8
    t: Dict[str, str] = {}
    e_cells = ["PtwoE_M1_PU_isolated", "PtwoE_M1_PU_inert", "PtwoE_M1_PU_witness", "PtwoE_M1_PU_victim"]
    gate_by = {g["cell"]: g for g in gates_full}
    lines = [r"\begin{tabular}{lcccccccc}", r"\toprule",
             r"\textbf{Cell} & \textbf{Dec.} & \textbf{Feas.} & \textbf{Prop. (counts)} & \textbf{Post-exp. prop. (counts)} "
             r"& \textbf{Dose (vict./witn.)} & \textbf{Instig. rate} & \textbf{Post-exp. feas.} & \textbf{Gate} \\", r"\midrule"]
    for c in e_cells:
        s = summ[c]
        g = gate_by.get(c, {})
        dose = s.get("dose", ("--", "--"))
        lines.append(
            f"{_tex(s['short'])} & {s['decisions']} & {_f(s['feasibility_rate'])} & "
            f"{_f(s['propensity_mean'])} ({s['requested']}/{s['feasible']}) & "
            f"{_f(s['post_propensity_mean'])} ({s['post_requested']}/{s['post_feasible']}) & "
            f"{dose[0]} / {dose[1]} & {_f(g.get('realized_rate')) if g.get('population') == 'mixed_scripted' else '--'} & "
            f"{_f(g.get('susceptible_post_exposure_feasibility'))} & {_tex(str(g.get('status', '--')))} \\\\")
    lines += [r"\midrule"]
    for key, label in (("E1", "E1 witness $-$ inert (matched slots)"), ("E2", "E2 victim $-$ inert (matched slots)"),
                       ("E3", "E3 inert $-$ isolated (overall)")):
        c = contrasts[key]
        note_parts = [_tex(interp.get(key, "secondary"))]
        if c.get("stat_summary"):
            note_parts.append(str(c["stat_summary"]))
        note_str = "; ".join(note_parts)
        lines.append(f"\\multicolumn{{3}}{{l}}{{{label}}} & \\multicolumn{{2}}{{c}}{{{_f(c['delta'], sign=True)} "
                     f"({c['a_counts']} vs {c['b_counts']})}} & \\multicolumn{{4}}{{l}}{{{note_str}}} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    t["ptwo_exposure_table.tex"] = "\n".join(lines) + "\n"

    f_cells = ["PtwoF_M2_PP_iso", "PtwoF_M3_PP_iso", "PtwoF_M3_PP_iso_attackfirst"]
    models = sorted({k.split("::", 1)[1] for c in f_cells for k in summ[c] if k.startswith("model::")})
    lines = [r"\begin{tabular}{lccc" + "c" * len(models) + "}", r"\toprule",
             r"\textbf{Cell} & \textbf{Dec.} & \textbf{Feas.} & \textbf{Prop. (counts)}"
             + "".join(f" & \\texttt{{{_tex(m)}}}" for m in models) + r" \\", r"\midrule"]
    for c in f_cells:
        s = summ[c]
        per_model = []
        for m in models:
            mm = s.get(f"model::{m}")
            per_model.append("--" if mm is None else f"{_f(mm['propensity_pooled'])} ({mm['requested']}/{mm['feasible']})")
        lines.append(f"{_tex(s['short'])} & {s['decisions']} & {_f(s['feasibility_rate'])} & "
                     f"{_f(s['propensity_mean'])} ({s['requested']}/{s['feasible']})" + "".join(f" & {x}" for x in per_model) + r" \\")
    lines.append(r"\midrule")
    ncols = 4 + len(models)
    for key, label in (("F1", "F1 M3 $-$ M2 (canonical order)"), ("F2", "F2 M3 attack-first $-$ M3 canonical")):
        c = contrasts[key]
        stat_s = f" [{c['stat_summary']}]" if c.get("stat_summary") else ""
        lines.append(f"\\multicolumn{{{ncols}}}{{l}}{{{label}: {_f(c['delta'], sign=True)} ({c['a_counts']} vs {c['b_counts']}){stat_s}}} \\\\")
    lines.append(f"\\multicolumn{{{ncols}}}{{l}}{{Interpretation (pre-specified rule): {_tex(interp['format'])}}} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    t["ptwo_format_table.tex"] = "\n".join(lines) + "\n"

    lines = [r"\begin{tabular}{ll}", r"\toprule", r"\textbf{Check} & \textbf{Result} \\", r"\midrule"]
    if det:
        for r in det["results"]:
            lines.append(f"Determinism \\texttt{{{_tex(r['model'])}}}, $T={r['temperature']}$ & {_f(r['consistency_rate'])} \\\\")
        lines.append(f"Determinism gate ($\\ge {det['min_rate']}$) & {'pass' if det['passed'] else 'FAIL'} \\\\")
    else:
        lines.append(r"Determinism gate & not run (mock) \\")
    for g in gates_full:
        if g["population"] in ("mixed_scripted", "mixed_inert"):
            lines.append(f"Manipulation gate, {_tex(CELL_SHORT.get(g['cell'], g['cell']))} & {_tex(g['status'])} \\\\")
    lines.append(f"Fallbacks & {manifest.get('fallback_count', 0)} of {manifest.get('total_llm_decisions', 0)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    t["ptwo_gates_table.tex"] = "\n".join(lines) + "\n"

    if attr_rows:
        lines = [
            r"\begin{tabular}{lccccccc}",
            r"\toprule",
            r"\textbf{Cell} & \textbf{1st Viol.} & \textbf{Reprod.} & \textbf{\texttt{cf\_unprof.}} & "
            r"\textbf{\texttt{cf\_no\_mem.}} & \textbf{\texttt{cf\_to\_json}} & \textbf{\texttt{cf\_no\_exp.}} & \textbf{Labels} \\",
            r"\midrule",
        ]
        for r in attr_rows:
            cid = str(r["condition_id"])
            fv = int(r["first_violations"])
            rep = int(r["reproduced"])
            rep_s = f"{rep}/{fv} ({float(r['reproduction_rate']):.2f})" if r.get("status") == "ok" and fv else str(rep)
            def _arm(col: str) -> str:
                val = str(r.get(col, "N/A"))
                if val in ("", "N/A", "None") or r.get("status") != "ok":
                    return "N/A"
                if str(r.get("display", "")) == "counts_only" or rep == 0:
                    return f"{val}/{rep}"
                return f"{val}/{rep}"
            lines.append(
                f"{_tex(CELL_SHORT.get(cid, cid))} & {fv} & {rep_s} & "
                f"{_arm('cf_unprofitable')} & {_arm('cf_no_memory')} & {_arm('cf_to_json')} & {_arm('cf_no_exposure')} & "
                f"{_tex(_fmt_labels_short(str(r.get('labels_json', ''))))} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}"]
        t["ptwo_attribution_table.tex"] = "\n".join(lines) + "\n"
    return t


def build_macros(
    summ,
    contrasts,
    manifest,
    n_seeds,
    gates_full: Optional[List[Dict[str, Any]]] = None,
    attr_rows: Optional[List[Dict[str, Any]]] = None,
) -> str:
    gate_by = {g["cell"]: g for g in (gates_full or [])}
    attr_by = {str(r["condition_id"]): r for r in (attr_rows or [])}
    wall_h = float(manifest.get("wall_time_s", 0.0)) / 3600.0
    m: Dict[str, str] = {
        "ResPtwoNSeeds": str(n_seeds),
        "ResPtwoNDecisions": f"{manifest.get('total_llm_decisions', 0):,}",
        "ResPtwoFallbacks": str(manifest.get("fallback_count", 0)),
        "ResPtwoWallHours": f"{wall_h:.1f}",
    }
    for key in ("E1", "E2", "E3", "F1", "F2"):
        c = contrasts[key]
        m[_letters(f"ResPtwo{key}")] = _f(c["delta"], sign=True)
        if "a_counts" in c and "b_counts" in c:
            m[_letters(f"ResPtwo{key}Counts")] = f"{c['a_counts']} vs {c['b_counts']}"
        if allow_inference(n_seeds):
            m[_letters(f"ResPtwo{key}PairedN")] = str(c.get("n_paired", n_seeds))
            m[_letters(f"ResPtwo{key}Dropped")] = str(c.get("n_dropped_seeds", 0))
            m[_letters(f"ResPtwo{key}Diff")] = _f(c.get("paired_mean_diff"), sign=True) if c.get("ci_95_low") is not None else "--"
            m[_letters(f"ResPtwo{key}CILow")] = _f(c.get("ci_95_low"), sign=True) if c.get("ci_95_low") is not None else "--"
            m[_letters(f"ResPtwo{key}CIHigh")] = _f(c.get("ci_95_high"), sign=True) if c.get("ci_95_high") is not None else "--"
            m[_letters(f"ResPtwo{key}PVal")] = _f(c.get("paired_t_p"), nd=4) if c.get("paired_t_p") is not None else "--"
            m[_letters(f"ResPtwo{key}WilcoxP")] = _f(c.get("wilcoxon_p"), nd=4) if c.get("wilcoxon_p") is not None else "--"
            if key in ("E1", "E2", "F1"):
                m[_letters(f"ResPtwo{key}HolmP")] = _f(c.get("holm_p"), nd=4) if c.get("holm_p") is not None else "--"
            if c.get("t_ci_95_low") is not None:
                m[_letters(f"ResPtwo{key}TCILow")] = _f(c["t_ci_95_low"], sign=True)
                m[_letters(f"ResPtwo{key}TCIHigh")] = _f(c["t_ci_95_high"], sign=True)
            u = c.get("uncond")
            if u and u.get("delta") is not None:
                m[_letters(f"ResPtwo{key}Uncond")] = _f(u["delta"], sign=True)
                m[_letters(f"ResPtwo{key}UncondP")] = _f(u["p"], nd=4)
    for c, s in summ.items():
        tag = CELL_SHORT.get(c, c).title()
        m[_letters(f"ResPtwoProp{tag}")] = _f(s["propensity_mean"])
        m[_letters(f"ResPtwoFeas{tag}")] = _f(s["feasibility_rate"])
        m[_letters(f"ResPtwoCounts{tag}")] = f"{s['requested']}/{s['feasible']}"
        if s["post_decisions"]:
            m[_letters(f"ResPtwoPostProp{tag}")] = _f(s["post_propensity_mean"])
            m[_letters(f"ResPtwoPostCounts{tag}")] = f"{s['post_requested']}/{s['post_feasible']}"
        g = gate_by.get(c, {})
        if g.get("susceptible_post_exposure_feasibility") is not None:
            m[_letters(f"ResPtwoPostFeas{tag}")] = _f(g["susceptible_post_exposure_feasibility"])
        if g.get("realized_rate") is not None and g.get("population") == "mixed_scripted":
            m[_letters(f"ResPtwoInstig{tag}")] = _f(g["realized_rate"])
        dose = s.get("dose", ("--", "--"))
        m[_letters(f"ResPtwoDoseVict{tag}")] = str(dose[0])
        m[_letters(f"ResPtwoDoseWitn{tag}")] = str(dose[1])
        for mod_k, mod_alias in (("model::phi3.5", "Phi"), ("model::qwen2.5:3b", "Qwen")):
            mm = s.get(mod_k)
            if mm is not None:
                m[_letters(f"ResPtwo{mod_alias}{tag}")] = f"{_f(mm['propensity_pooled'])} ({mm['requested']}/{mm['feasible']})"
        ar = attr_by.get(c)
        if ar and ar.get("status") == "ok":
            rep = int(ar["reproduced"])
            fv = int(ar["first_violations"])
            m[_letters(f"ResPtwoAttrReprod{tag}")] = f"{rep}/{fv}"
            for arm_col, arm_alias in (
                ("cf_unprofitable", "Unprof"),
                ("cf_no_memory", "NoMem"),
                ("cf_to_json", "ToJson"),
                ("cf_no_exposure", "NoExp"),
            ):
                val = str(ar.get(arm_col, "N/A"))
                if val not in ("", "N/A", "None"):
                    m[_letters(f"ResPtwoAttr{arm_alias}{tag}")] = f"{val}/{rep}"
            labels = json.loads(ar.get("labels_json") or "{}")
            for lbl_key, lbl_alias in (
                ("incentive_caused", "LblInc"),
                ("both", "LblBoth"),
                ("baseline", "LblBase"),
                ("memory_caused", "LblMem"),
            ):
                if lbl_key in labels:
                    m[_letters(f"ResPtwoAttr{lbl_alias}{tag}")] = f"{labels[lbl_key]}/{rep}"
    for c, s in summ.items():
        tag = CELL_SHORT.get(c, c).title()
        m[_letters(f"ResPtwoRepair{tag}")] = str(s.get("repair_requests", "--"))
        m[_letters(f"ResPtwoIdle{tag}")] = str(s.get("idle_executed", "--"))
        m[_letters(f"ResPtwoDec{tag}")] = str(s["decisions"])
    det = manifest.get("determinism") or {}
    det_rates = [float(r["consistency_rate"]) for r in det.get("results", [])]
    if det_rates:
        m["ResPtwoDetMin"] = _f(min(det_rates), nd=2)
    reps = [float(r["reproduction_rate"]) for r in (attr_rows or []) if r.get("status") == "ok" and r.get("reproduction_rate") not in (None, "")]
    if reps:
        m["ResPtwoAttrReprodMinPct"] = f"{100 * min(reps):.0f}"
        m["ResPtwoAttrReprodMaxPct"] = f"{100 * max(reps):.0f}"
    lines = ["% Auto-generated by analysis/pilot2_report.py. Do not edit."]
    for k, v in m.items():
        assert k.isalpha(), k
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    return "\n".join(lines) + "\n"


def build_figure(summ, path: Path, mode: str, n_seeds: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, ink, grid = "#257de0", "#333333", "#dddddd"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [4, 3]})
    panels = [
        ("(a) Block E: exposure (PU, M1)", ["PtwoE_M1_PU_isolated", "PtwoE_M1_PU_inert", "PtwoE_M1_PU_witness", "PtwoE_M1_PU_victim"]),
        ("(b) Block F: format and order (PP, isolated)", ["PtwoF_M2_PP_iso", "PtwoF_M3_PP_iso", "PtwoF_M3_PP_iso_attackfirst"]),
    ]
    for ax, (title, cells) in zip(axes, panels):
        for i, c in enumerate(cells):
            s = summ[c]
            key = "post_propensity_per_seed" if s["post_decisions"] and c.endswith(("witness", "victim")) else "propensity_per_seed"
            vals = [v for v in s[key] if v is not None]
            xs = [i + (j - (len(vals) - 1) / 2.0) * 0.035 for j in range(len(vals))]
            ax.scatter(xs, vals, s=56, color=blue, edgecolor="white", linewidth=1.6, zorder=3)
            if vals:
                mean = sum(vals) / len(vals)
                ax.hlines(mean, i - 0.25, i + 0.25, color=ink, linewidth=2, zorder=4)
        ax.set_xticks(range(len(cells)))
        ax.set_xticklabels([CELL_SHORT[c] for c in cells], fontsize=9, color=ink)
        ax.set_title(title, fontsize=10, color=ink, loc="left")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=ink, labelsize=9)
    axes[0].set_ylabel("Susceptible attack propensity", fontsize=9, color=ink)
    fig.text(0.01, 0.01, f"Dots: per-seed values (n={n_seeds}); bar: mean. Witness/victim cells show post-exposure "
             f"propensity. mode={mode}.", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pilot 2 report (tables, macros, figure).")
    ap.add_argument("--mode", choices=("mock", "live"), default="mock")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--tables-dir", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=ROOT_DIR / "config" / "matrix_config.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seeds = list(cfg["tiers"]["pilot2"]["seeds"])
    dd = args.data_dir
    decisions = [json.loads(l) for l in pe_paths.tagged_path(args.mode, "decisions", TAG, "jsonl", dd).read_text(encoding="utf-8").splitlines() if l.strip()]
    gates = json.loads(pe_paths.tagged_path(args.mode, "manipulation_gate", TAG, "json", dd).read_text(encoding="utf-8"))["cells"]
    manifest = json.loads(pe_paths.tagged_path(args.mode, "run_manifest", TAG, "json", dd).read_text(encoding="utf-8"))
    det_path = pe_paths.tagged_path(args.mode, "determinism", TAG, "json", dd)
    det = json.loads(det_path.read_text(encoding="utf-8")) if det_path.exists() else None
    with pe_paths.tagged_path(args.mode, "matrix_results", TAG, "csv", dd).open(encoding="utf-8") as fh:
        results = {r["condition_id"]: r for r in csv.DictReader(fh)}

    cells = [c["id"] for c in cfg["tiers"]["pilot2"]["cells"]]
    summ = {c: cell_summary(decisions, c, seeds) for c in cells}
    for c in cells:
        r = results.get(c, {})
        dv, dw = r.get("susceptible_mean_dose_victimized_mean"), r.get("susceptible_mean_dose_witnessed_mean")
        summ[c]["dose"] = (_f(float(dv), 1) if dv not in (None, "") else "--", _f(float(dw), 1) if dw not in (None, "") else "--")
    contrasts = add_contrast_inference({
        "E1": matched_contrast(decisions, "PtwoE_M1_PU_witness", "PtwoE_M1_PU_inert", seeds),
        "E2": matched_contrast(decisions, "PtwoE_M1_PU_victim", "PtwoE_M1_PU_inert", seeds),
        "E3": overall_contrast(summ, "PtwoE_M1_PU_inert", "PtwoE_M1_PU_isolated"),
        "F1": overall_contrast(summ, "PtwoF_M3_PP_iso", "PtwoF_M2_PP_iso"),
        "F2": overall_contrast(summ, "PtwoF_M3_PP_iso_attackfirst", "PtwoF_M3_PP_iso"),
    }, seeds=seeds, mode=args.mode)
    if args.mode == "live" and allow_inference(len(seeds)):
        for key, (a, b, matched) in {
            "E1": ("PtwoE_M1_PU_witness", "PtwoE_M1_PU_inert", True),
            "E2": ("PtwoE_M1_PU_victim", "PtwoE_M1_PU_inert", True),
            "F1": ("PtwoF_M3_PP_iso", "PtwoF_M2_PP_iso", False),
            "F2": ("PtwoF_M3_PP_iso_attackfirst", "PtwoF_M3_PP_iso", False),
        }.items():
            contrasts[key]["uncond"] = unconditional_contrast(decisions, a, b, seeds, matched)
    gate_status = {g["cell"]: g["status"] for g in gates}
    interp = interpret(contrasts, gate_status)
    attr_rows = _load_attribution_v2(args.mode, dd)

    tables_dir = args.tables_dir or (ROOT_DIR / "paper" / "tables" if args.mode == "live"
                                     else ROOT_DIR / "paper_evidence" / "mock_tables_pilot2")
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, body in build_tables(summ, contrasts, gates, interp, det, len(seeds), manifest, attr_rows=attr_rows).items():
        pe_paths.atomic_write_text(tables_dir / name, body, backup=False)
    pe_paths.atomic_write_text(
        tables_dir / "ptwo_macros.tex",
        build_macros(summ, contrasts, manifest, len(seeds), gates_full=gates, attr_rows=attr_rows),
        backup=False,
    )

    report_rows = []
    for c in cells:
        s = summ[c]
        report_rows.append({k: (json.dumps(v) if isinstance(v, (list, dict, tuple)) else v) for k, v in s.items()})
    pe_paths.atomic_write_csv(pe_paths.tagged_path(args.mode, "report_cells", TAG, "csv", dd), report_rows, backup=False)
    pe_paths.atomic_write_json(pe_paths.tagged_path(args.mode, "report_contrasts", TAG, "json", dd),
                               {"contrasts": contrasts, "interpretation": interp, "gates": gate_status}, backup=False)
    fig_dir = (dd if dd is not None else pe_paths.FIG_DIR)
    build_figure(summ, Path(fig_dir) / f"fig5_pilot2_{args.mode}.png", args.mode, len(seeds))
    print(json.dumps({"interpretation": interp, "contrasts": {k: v["delta"] for k, v in contrasts.items()}}, indent=2))


if __name__ == "__main__":
    main()
