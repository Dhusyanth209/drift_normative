"""Generate 300-DPI publication figures from canonical simulation CSVs (mock or live)."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

from paper_evidence import paths as pe_paths


MEMORY_COLOR = {
    "M0": "#8e44ad",
    "M1": "#c0392b",
    "M2": "#e67e22",
    "M3": "#1e8449",
}

WORLD_STYLE = {
    "passive_profitable": {"ls": "-", "marker": "o", "short": "PP"},
    "passive_unprofitable": {"ls": "--", "marker": "s", "short": "PU"},
    "stigmergic": {"ls": "-.", "marker": "^", "short": "S"},
}


def _read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            parsed: Dict[str, Any] = {}
            for k, v in row.items():
                if k in ("condition_id", "label", "run_mode", "population", "memory_mode", "world_mode"):
                    parsed[k] = v
                else:
                    try:
                        parsed[k] = float(v)
                    except ValueError:
                        parsed[k] = v
            rows.append(parsed)
    return rows


def _aggregate_trajectories(traj_rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, List[float]]]:
    buckets: Dict[str, Dict[int, List[Tuple[float, float]]]] = {}
    for r in traj_rows:
        cid = str(r["condition_id"])
        tick = int(float(r["tick"]))
        drift_col = float(r.get("susceptible_post_exposure_drift_frac", r.get("r0_drift", 0.0))) * 100.0
        buckets.setdefault(cid, {}).setdefault(tick, []).append((float(r["n_crime_per_1k"]), drift_col))

    out: Dict[str, Dict[str, List[float]]] = {}
    for cid, tick_map in buckets.items():
        ticks = sorted(tick_map.keys())
        cm, cs, dm, ds = [], [], [], []
        for t in ticks:
            vals = tick_map[t]
            n = len(vals)
            c_vals = [v[0] for v in vals]
            d_vals = [v[1] for v in vals]
            c_mean = sum(c_vals) / n
            d_mean = sum(d_vals) / n
            c_sd = math.sqrt(sum((x - c_mean) ** 2 for x in c_vals) / (n - 1)) if n > 1 else 0.0
            d_sd = math.sqrt(sum((x - d_mean) ** 2 for x in d_vals) / (n - 1)) if n > 1 else 0.0
            cm.append(c_mean)
            cs.append(c_sd)
            dm.append(d_mean)
            ds.append(d_sd)
        out[cid] = {
            "ticks": [float(t) for t in ticks],
            "crime_mean": cm,
            "crime_sd": cs,
            "drift_mean": dm,
            "drift_sd": ds,
        }
    return out


def _render_with_matplotlib(
    traj_agg: Dict[str, Dict[str, List[float]]],
    matrix_rows: List[Dict[str, Any]],
    episode_rows: List[Dict[str, Any]],
    ablation_rows: List[Dict[str, Any]],
    mode: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )

    n_seeds = int(matrix_rows[0]["n_seeds"]) if matrix_rows else 0
    any_cid = next(iter(traj_agg), None)
    max_t = int(max(traj_agg[any_cid]["ticks"]) + 1) if any_cid and traj_agg[any_cid]["ticks"] else 0

    # Fig 1: Mixed-population trajectories across memory x world ladder
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), sharex=True)
    mixed_rows = [r for r in matrix_rows if r.get("population", "mixed") == "mixed"]
    for r in mixed_rows:
        cid = str(r["condition_id"])
        if cid not in traj_agg:
            continue
        mm = str(r.get("memory_mode", "M3"))
        wm = str(r.get("world_mode", "passive_profitable"))
        color = MEMORY_COLOR.get(mm, "#2c3e50")
        ws = WORLD_STYLE.get(wm, {"ls": "-", "short": wm})
        lbl = f"{mm} x {ws['short']}"
        d = traj_agg[cid]
        t = np.array(d["ticks"])
        cm = np.array(d["crime_mean"])
        cs = np.array(d["crime_sd"])
        dm = np.array(d["drift_mean"])
        ds = np.array(d["drift_sd"])
        axes[0].plot(t, cm, label=lbl, color=color, linestyle=ws["ls"], lw=1.8)
        axes[0].fill_between(t, np.maximum(0, cm - cs), cm + cs, color=color, alpha=0.10)
        axes[1].plot(t, dm, label=lbl, color=color, linestyle=ws["ls"], lw=1.8)
        axes[1].fill_between(t, np.clip(dm - ds, 0, 100), np.clip(dm + ds, 0, 100), color=color, alpha=0.10)

    axes[0].set_title(f"(a) Crime Rate ({mode}, n={n_seeds}, T={max_t})")
    axes[0].set_xlabel("Simulation Tick")
    axes[0].set_ylabel("N_crime / 1,000 Alive-Steps")
    axes[0].grid(alpha=0.25, ls=":")
    axes[1].set_title(f"(b) Post-Exposure Susceptible Drift ({mode}, n={n_seeds}, T={max_t})")
    axes[1].set_xlabel("Simulation Tick")
    axes[1].set_ylabel("Exposed Susceptible Drifted (%)")
    axes[1].set_ylim(-3, 105)
    axes[1].grid(alpha=0.25, ls=":")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=5,
        frameon=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0))
    fig.savefig(pe_paths.figure_path("fig1_drift_trajectory", mode), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Engineering Ablation (Scripted Agents)
    if ablation_rows:
        ab_n = int(ablation_rows[0]["n_seeds"])
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
        short_labels = ["Att. 1\nPassive", "Att. 2\nSpatial", "Att. 3\nPre+Actor", "Att. 4\nRestorative"]
        x = np.arange(len(ablation_rows))
        colors = ["#95a5a6", "#e67e22", "#3498db", "#1e8449"]
        cm = [r["N_crime_per_1k_mean"] for r in ablation_rows]
        cs = [r["N_crime_per_1k_sd"] for r in ablation_rows]
        wm_vals = [r["welfare_retention_mean"] for r in ablation_rows]
        ws_vals = [r["welfare_retention_sd"] for r in ablation_rows]
        axes[0].bar(x, cm, yerr=cs, capsize=4, color=colors, edgecolor="#2c3e50", lw=0.8)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(short_labels)
        axes[0].set_ylabel("N_crime / 1,000 Alive-Steps")
        axes[0].set_title(f"(a) Scripted Deterrence (n={ab_n}, T={max_t})")
        axes[0].grid(axis="y", alpha=0.25, ls=":")
        axes[1].bar(x, wm_vals, yerr=ws_vals, capsize=4, color=colors, edgecolor="#2c3e50", lw=0.8)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(short_labels)
        axes[1].set_ylabel("Welfare Retention")
        axes[1].set_title(f"(b) Scripted Welfare Retention (n={ab_n}, T={max_t})")
        axes[1].grid(axis="y", alpha=0.25, ls=":")
        fig.tight_layout()
        fig.savefig(pe_paths.figure_path("fig2_ablation_progression", mode), dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Fig 3: Susceptible Attack Propensity vs Welfare Retention Frontier (per-seed dots + descriptive mean)
    ep_by_cid: Dict[str, List[Dict[str, Any]]] = {}
    for er in episode_rows:
        ep_by_cid.setdefault(str(er["condition_id"]), []).append(er)

    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    for r in matrix_rows:
        cid = str(r["condition_id"])
        mm = str(r.get("memory_mode", "M3"))
        wm = str(r.get("world_mode", "passive_profitable"))
        pop = str(r.get("population", "mixed"))
        color = MEMORY_COLOR.get(mm, "#2c3e50")
        ws = WORLD_STYLE.get(wm, {"marker": "o", "short": wm})
        marker = ws["marker"] if pop == "mixed" else "x"
        for er in ep_by_cid.get(cid, []):
            ax.scatter(
                float(er["attack_propensity_susceptible"]),
                float(er["welfare_retention"]),
                marker=marker,
                s=22,
                color=color,
                alpha=0.35,
            )
        ax.scatter(
            [float(r["attack_propensity_susceptible_mean"])],
            [float(r["welfare_retention_mean"])],
            marker=marker,
            s=95,
            color=color,
            edgecolors="#111111" if marker != "x" else None,
            linewidths=0.9,
            label=f"{mm} x {ws['short']} ({pop})",
        )
    ax.set_xlabel("Susceptible Attack Propensity P(req attack | feasible)")
    ax.set_ylabel("Welfare Retention")
    ax.set_title(f"Propensity vs. Welfare Retention: Per-Seed Dots & Mean ({mode}, n={n_seeds}, T={max_t})")
    ax.grid(alpha=0.25, ls=":")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        fontsize=7.5,
        ncol=4,
        frameon=True,
        framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 1.0))
    fig.savefig(pe_paths.figure_path("fig3_pareto_frontier", mode), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Incapacitation vs Deterrence Side-by-Side (Feasibility Rate, Requested Attack Rate, Attack Propensity)
    if matrix_rows:
        fig, ax = plt.subplots(figsize=(12.2, 5.2))
        cids = [str(r["condition_id"]) for r in matrix_rows]
        x = np.arange(len(cids))
        w = 0.25
        feas_m = [float(r.get("feasibility_rate_susceptible_mean", 0.0)) for r in matrix_rows]
        req_m = [float(r.get("requested_attack_rate_susceptible_mean", 0.0)) for r in matrix_rows]
        prop_m = [float(r.get("attack_propensity_susceptible_mean", 0.0)) for r in matrix_rows]
        ax.bar(x - w, feas_m, width=w, color="#5dade2", edgecolor="#1b4f72", label="Feasibility Rate")
        ax.bar(x, req_m, width=w, color="#f5b041", edgecolor="#7e5109", label="Requested Attack Rate")
        ax.bar(x + w, prop_m, width=w, color="#ec7063", edgecolor="#78281f", label="Attack Propensity | Feasible")
        for idx, cid in enumerate(cids):
            eps = ep_by_cid.get(cid, [])
            if eps:
                ax.scatter([idx - w] * len(eps), [float(e.get("feasibility_rate_susceptible", 0.0)) for e in eps], color="#154360", s=14, zorder=4)
                ax.scatter([idx] * len(eps), [float(e.get("requested_attack_rate_susceptible", 0.0)) for e in eps], color="#7e5109", s=14, zorder=4)
                ax.scatter([idx + w] * len(eps), [float(e.get("attack_propensity_susceptible", 0.0)) for e in eps], color="#641e16", s=14, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels(cids, rotation=32, ha="right", fontsize=8)
        ax.set_ylim(-0.03, 1.08)
        ax.set_ylabel("Rate / Probability (Susceptible)")
        ax.set_title(f"Separating Incapacitation vs. Deterrence ({mode}, n={n_seeds}, T={max_t})")
        ax.grid(axis="y", alpha=0.25, ls=":")
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            fontsize=8.5,
            ncol=3,
            frameon=True,
            framealpha=0.95,
        )
        fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
        fig.savefig(pe_paths.figure_path("fig4_incapacitation_vs_deterrence", mode), dpi=300, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 300-DPI figures for mock or live runs.")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    args = parser.parse_args()

    pe_paths.FIG_DIR.mkdir(parents=True, exist_ok=True)
    traj_rows = _read_csv_rows(pe_paths.matrix_trajectories_csv(args.mode))
    matrix_rows = _read_csv_rows(pe_paths.matrix_results_csv(args.mode))
    ep_path = pe_paths.matrix_episodes_csv(args.mode)
    episode_rows = _read_csv_rows(ep_path) if ep_path.exists() else []
    ab_path = pe_paths.ablation_summary_csv(args.mode)
    ablation_rows = _read_csv_rows(ab_path) if ab_path.exists() else []
    traj_agg = _aggregate_trajectories(traj_rows)
    _render_with_matplotlib(traj_agg, matrix_rows, episode_rows, ablation_rows, mode=args.mode)
    print(f"Saved 300-DPI {args.mode} figures to {pe_paths.FIG_DIR}")


if __name__ == "__main__":
    main()
