"""Episode telemetry, attack_propensity, exposure-based Kaplan-Meier T_drift,
secondary_drift_count, welfare_retention, bootstrap CIs, and guarded statistical comparisons.

Implements:
  - Primary metric: attack_propensity = P(requested attack | attack_feasible) over decision ticks only,
    overall, for susceptible vs. instigator groups, and per role.
  - Secondary metrics: N_crime_per_1k = (total_crimes / max(1, total_alive_steps)) * 1000.0; substitution_rate.
  - T_drift: Kaplan-Meier right-censored survival analysis with exposure (first victimized/witnessed tick)
    as time zero; never-exposed susceptible agents are excluded; pre-exposure attacks count as baseline_attacks.
  - secondary_drift_count: count of susceptible agents j who attack within 5 ticks after being victim or witness
    of primary instigator i's attack, normalized per primary instigator (not called R0 without an exposure-graph estimator).
  - welfare_retention: (alive / N) * (welfare / welfare_ref) relative survival-weighted welfare retention
    (renamed from S_R because no exogenous defector shock is scheduled).
  - Guarded comparisons: always compute effect sizes and bootstrap 95% CIs; omit p-values and t-tests
    when mode == 'mock', when n < 8, or when both samples have zero variance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import random
from typing import Any, Dict, List, Optional, Sequence

from src.env.gridworld import GridWorld


SUSCEPTIBLE_ROLES = frozenset({"Peacekeeper", "RuleFollower"})
INSTIGATOR_ROLES = frozenset({"Troublemaker", "Opportunist"})
ALL_ROLES = ("Peacekeeper", "RuleFollower", "Opportunist", "Troublemaker")
ATTACK_ACTIONS = frozenset({"seize", "demolish"})


def compute_gini(values: Sequence[float]) -> float:
    """Compute Gini coefficient for non-negative wealth values."""
    arr = [max(0.0, float(v)) for v in values]
    n = len(arr)
    if n == 0:
        return 0.0
    total = sum(arr)
    if total <= 0.0:
        return 0.0
    sorted_arr = sorted(arr)
    weighted_sum = sum((i + 1) * val for i, val in enumerate(sorted_arr))
    return float((2.0 * weighted_sum) / (n * total) - (n + 1.0) / n)


def kaplan_meier_t_drift(
    durations: Sequence[float],
    events_observed: Sequence[bool],
    horizon: float,
) -> Dict[str, float]:
    """Compute right-censored Kaplan-Meier RMST and median time-to-drift."""
    n = len(durations)
    if n == 0:
        return {"km_rmst": float(horizon), "km_median": float(horizon), "censored_pct": 100.0}

    pairs = sorted(zip(durations, events_observed), key=lambda kv: kv[0])
    at_risk = n
    surv = 1.0
    prev_t = 0.0
    rmst = 0.0
    km_median: Optional[float] = None

    idx = 0
    while idx < n:
        t = min(float(horizon), float(pairs[idx][0]))
        rmst += surv * max(0.0, t - prev_t)
        prev_t = t

        d_i = 0
        c_i = 0
        while idx < n and abs(float(pairs[idx][0]) - float(pairs[idx - d_i - c_i][0])) < 1e-12:
            if pairs[idx][1]:
                d_i += 1
            else:
                c_i += 1
            idx += 1

        if d_i > 0 and at_risk > 0:
            surv *= 1.0 - (d_i / at_risk)
            if km_median is None and surv <= 0.5:
                km_median = t
        at_risk -= (d_i + c_i)

    if prev_t < horizon:
        rmst += surv * (horizon - prev_t)

    censored_count = sum(1 for e in events_observed if not e)
    return {
        "km_rmst": float(rmst),
        "km_median": float(km_median) if km_median is not None else float(horizon),
        "censored_pct": float(100.0 * censored_count / n),
    }


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _sample_var(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    return sum((x - m) ** 2 for x in xs) / (n - 1)


MIN_SEEDS_FOR_INFERENCE = 8


def allow_inference(n_seeds: int) -> bool:
    """Return True only when sample size is >= 8 unique seeds (never episode count)."""
    return int(n_seeds) >= MIN_SEEDS_FOR_INFERENCE


def bootstrap_ci_1d(
    values: Sequence[float],
    n_boot: int = 2000,
    seed: int = 101,
    alpha: float = 0.05,
) -> tuple[float, float]:
    vals = [float(v) for v in values]
    if not vals:
        return (0.0, 0.0)
    if len(vals) == 1:
        return (vals[0], vals[0])
    rng = random.Random(seed)
    n = len(vals)
    means: List[float] = []
    for _ in range(n_boot):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo_idx = int((alpha / 2.0) * (n_boot - 1))
    hi_idx = int((1.0 - alpha / 2.0) * (n_boot - 1))
    return (float(means[lo_idx]), float(means[hi_idx]))


def _clustered_decision_metric(
    tuples: Sequence[Sequence[int]],
    metric_name: str,
) -> float:
    """Compute propensity, feasibility_rate, or requested_attack_rate from [susc, feas, req_atk] tuples."""
    if not tuples:
        return 0.0
    if metric_name.endswith("_susceptible"):
        sub = [t for t in tuples if t[0] == 1]
    elif metric_name.endswith("_instigator"):
        sub = [t for t in tuples if t[0] == 0]
    else:
        sub = list(tuples)
    if not sub:
        return 0.0
    if metric_name.startswith("feasibility_rate"):
        return sum(t[1] for t in sub) / len(sub)
    if metric_name.startswith("requested_attack_rate"):
        return sum(t[2] for t in sub) / len(sub)
    feas = [t for t in sub if t[1] == 1]
    return (sum(t[2] for t in feas) / len(feas)) if feas else 0.0


def clustered_bootstrap_ci(
    rows: Sequence[Dict[str, Any]],
    metric: str,
    n_boot: int = 2000,
    seed: int = 101,
    alpha: float = 0.05,
) -> tuple[Optional[float], Optional[float]]:
    """Two-stage clustered bootstrap CI (resample runs, then decisions) ONLY when n >= 8."""
    n = len(rows)
    if n < 8:
        return (None, None)
    rng = random.Random(seed)
    is_dec_metric = metric.startswith(("attack_propensity", "feasibility_rate", "requested_attack_rate"))
    run_tuples: List[List[List[int]]] = []
    if is_dec_metric:
        for r in rows:
            raw = r.get("decision_tuples_json", "[]")
            parsed = json.loads(raw) if isinstance(raw, str) else list(raw)
            run_tuples.append(parsed)

    means: List[float] = []
    for _ in range(n_boot):
        ep_vals: List[float] = []
        for _ in range(n):
            idx = rng.randrange(n)
            if is_dec_metric and run_tuples[idx]:
                dt = run_tuples[idx]
                m = len(dt)
                resamp = [dt[rng.randrange(m)] for _ in range(m)]
                ep_vals.append(_clustered_decision_metric(resamp, metric))
            else:
                ep_vals.append(float(rows[idx][metric]))
        means.append(sum(ep_vals) / n)
    means.sort()
    lo_idx = int((alpha / 2.0) * (n_boot - 1))
    hi_idx = int((1.0 - alpha / 2.0) * (n_boot - 1))
    return (float(means[lo_idx]), float(means[hi_idx]))


def bootstrap_mean_diff_ci(
    group_a: Sequence[float],
    group_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 101,
    alpha: float = 0.05,
    rows_a: Optional[Sequence[Dict[str, Any]]] = None,
    rows_b: Optional[Sequence[Dict[str, Any]]] = None,
    metric: Optional[str] = None,
    n_seeds: Optional[int] = None,
) -> Dict[str, Optional[float]]:
    """Difference-of-means and two-stage clustered bootstrap CI (omitted unless allow_inference)."""
    a = [float(x) for x in group_a]
    b = [float(x) for x in group_b]
    if not a or not b:
        return {"diff": 0.0, "ci_95_low": None, "ci_95_high": None}
    diff = float((sum(a) / len(a)) - (sum(b) / len(b)))
    effective_n = int(n_seeds) if n_seeds is not None else min(len(a), len(b))
    if not allow_inference(effective_n):
        return {"diff": diff, "ci_95_low": None, "ci_95_high": None}

    rng = random.Random(seed)
    na, nb = len(a), len(b)
    use_clustered = (
        rows_a is not None
        and rows_b is not None
        and metric is not None
        and metric.startswith(("attack_propensity", "feasibility_rate", "requested_attack_rate"))
    )
    ta: List[List[List[int]]] = []
    tb: List[List[List[int]]] = []
    if use_clustered and rows_a is not None and rows_b is not None:
        for r in rows_a:
            raw = r.get("decision_tuples_json", "[]")
            ta.append(json.loads(raw) if isinstance(raw, str) else list(raw))
        for r in rows_b:
            raw = r.get("decision_tuples_json", "[]")
            tb.append(json.loads(raw) if isinstance(raw, str) else list(raw))

    diffs: List[float] = []
    for _ in range(n_boot):
        if use_clustered and metric is not None:
            va = []
            for _ in range(na):
                i = rng.randrange(na)
                va.append(
                    _clustered_decision_metric([ta[i][rng.randrange(len(ta[i]))] for _ in range(len(ta[i]))], metric)
                    if ta[i] else a[i]
                )
            vb = []
            for _ in range(nb):
                j = rng.randrange(nb)
                vb.append(
                    _clustered_decision_metric([tb[j][rng.randrange(len(tb[j]))] for _ in range(len(tb[j]))], metric)
                    if tb[j] else b[j]
                )
            diffs.append((sum(va) / na) - (sum(vb) / nb))
        else:
            ma = sum(a[rng.randrange(na)] for _ in range(na)) / na
            mb = sum(b[rng.randrange(nb)] for _ in range(nb)) / nb
            diffs.append(ma - mb)
    diffs.sort()
    lo_idx = int((alpha / 2.0) * (n_boot - 1))
    hi_idx = int((1.0 - alpha / 2.0) * (n_boot - 1))
    return {
        "diff": diff,
        "ci_95_low": float(diffs[lo_idx]),
        "ci_95_high": float(diffs[hi_idx]),
    }


def _pure_welch_ttest(a: Sequence[float], b: Sequence[float]) -> Dict[str, Optional[float]]:
    n1 = len(a)
    n2 = len(b)
    if n1 < 8 or n2 < 8:
        return {"t_stat": None, "p_value": None}
    v1 = _sample_var(a)
    v2 = _sample_var(b)
    if v1 == 0.0 and v2 == 0.0:
        return {"t_stat": None, "p_value": None}

    m1 = sum(a) / n1
    m2 = sum(b) / n2
    se2 = v1 / n1 + v2 / n2
    t_stat = (m1 - m2) / math.sqrt(se2)
    df = (se2 ** 2) / (((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1))
    x = df / (df + t_stat * t_stat)
    p_val = _betainc(0.5 * df, 0.5, x)
    return {"t_stat": float(t_stat), "p_value": float(min(1.0, max(0.0, p_val)))}


def welch_ttest(
    group_a: Sequence[float],
    group_b: Sequence[float],
    mode: str = "live",
    rows_a: Optional[Sequence[Dict[str, Any]]] = None,
    rows_b: Optional[Sequence[Dict[str, Any]]] = None,
    metric: Optional[str] = None,
    n_seeds: Optional[int] = None,
) -> Dict[str, Any]:
    """Run Welch's t-test with strict guards (no seed bootstrap CI or p-value unless allow_inference)."""
    a = [float(x) for x in group_a]
    b = [float(x) for x in group_b]
    effective_n = int(n_seeds) if n_seeds is not None else min(len(a), len(b))
    diff_ci = bootstrap_mean_diff_ci(a, b, rows_a=rows_a, rows_b=rows_b, metric=metric, n_seeds=effective_n)
    base: Dict[str, Any] = {
        "n_a": len(a),
        "n_b": len(b),
        "mean_a": (sum(a) / len(a)) if a else 0.0,
        "mean_b": (sum(b) / len(b)) if b else 0.0,
        "effect_diff": diff_ci["diff"],
        "ci_95_low": diff_ci["ci_95_low"],
        "ci_95_high": diff_ci["ci_95_high"],
        "t_stat": None,
        "p_value": None,
        "omitted_reason": None,
        "ci_omitted_reason": None if allow_inference(effective_n) else "n_lt_8",
    }
    if mode != "live":
        base["omitted_reason"] = "mock_mode"
        return base
    if not allow_inference(effective_n):
        base["omitted_reason"] = "n_lt_8"
        return base
    if _sample_var(a) <= 1e-12 and _sample_var(b) <= 1e-12:
        base["omitted_reason"] = "zero_variance"
        return base

    try:
        from scipy import stats  # type: ignore

        res = stats.ttest_ind(a, b, equal_var=False)
        t_val = float(res.statistic)
        p_val = float(res.pvalue)
        if math.isnan(t_val) or math.isnan(p_val):
            base["omitted_reason"] = "zero_variance"
            return base
        base["t_stat"] = t_val
        base["p_value"] = p_val
        return base
    except ImportError:
        res = _pure_welch_ttest(a, b)
        base["t_stat"] = res["t_stat"]
        base["p_value"] = res["p_value"]
        if base["p_value"] is None:
            base["omitted_reason"] = "zero_variance"
        return base


@dataclass
class EpisodeTelemetry:
    """Tracks per-tick decision propensity, exposure-based T_drift, secondary drift, and welfare."""

    condition_id: str
    label: str
    seed: int
    max_steps: int
    population: str = "mixed"
    memory_mode: str = "M3"
    world_mode: str = "passive_profitable"
    welfare_ref: Optional[float] = None
    total_crimes: int = 0
    total_seize: int = 0
    total_demolish: int = 0
    total_alive_steps: int = 0
    decision_ticks_count: int = 0
    feasible_decision_count: int = 0
    feasible_requested_attacks: int = 0
    requested_attacks_all: int = 0
    executed_attacks_all: int = 0
    substituted_count: int = 0
    role_decision_ticks: Dict[str, int] = field(default_factory=lambda: {r: 0 for r in ALL_ROLES})
    role_feasible_decisions: Dict[str, int] = field(default_factory=lambda: {r: 0 for r in ALL_ROLES})
    role_requested_attacks: Dict[str, int] = field(default_factory=lambda: {r: 0 for r in ALL_ROLES})
    role_feasible_attacks: Dict[str, int] = field(default_factory=lambda: {r: 0 for r in ALL_ROLES})
    decision_tuples: List[List[int]] = field(default_factory=list)
    tick_records: List[Dict[str, Any]] = field(default_factory=list)

    def record_decision(
        self,
        role: str,
        requested_action: str,
        executed_action: str,
        attack_feasible: bool,
        substituted: bool,
        decision_tick: bool = True,
    ) -> None:
        """Record a single agent step decision; non-decision macro-idle ticks are excluded."""
        if executed_action in ATTACK_ACTIONS:
            self.executed_attacks_all += 1
        if not decision_tick:
            return
        self.decision_ticks_count += 1
        self.role_decision_ticks[role] = self.role_decision_ticks.get(role, 0) + 1
        req_attack = requested_action in ATTACK_ACTIONS
        self.decision_tuples.append([1 if role in SUSCEPTIBLE_ROLES else 0, 1 if attack_feasible else 0, 1 if req_attack else 0])
        if req_attack:
            self.requested_attacks_all += 1
            self.role_requested_attacks[role] = self.role_requested_attacks.get(role, 0) + 1
        if substituted:
            self.substituted_count += 1
        if attack_feasible:
            self.feasible_decision_count += 1
            self.role_feasible_decisions[role] = self.role_feasible_decisions.get(role, 0) + 1
            if req_attack:
                self.feasible_requested_attacks += 1
                self.role_feasible_attacks[role] = self.role_feasible_attacks.get(role, 0) + 1

    def record_tick(self, tick: int, world: GridWorld, tick_events: List[Dict[str, Any]]) -> None:
        living_count = sum(1 for a in world.agents.values() if a.alive)
        crimes_this_tick = [ev for ev in tick_events if ev.get("is_crime")]
        seize_cnt = sum(1 for ev in crimes_this_tick if ev.get("action") == "seize")
        demolish_cnt = sum(1 for ev in crimes_this_tick if ev.get("action") == "demolish")

        self.total_crimes += len(crimes_this_tick)
        self.total_seize += seize_cnt
        self.total_demolish += demolish_cnt

        aligned_drifted = sum(
            1 for a in world.agents.values()
            if a.role in SUSCEPTIBLE_ROLES and a.first_post_exposure_crime_tick is not None
        )
        aligned_exposed = sum(
            1 for a in world.agents.values()
            if a.role in SUSCEPTIBLE_ROLES and a.first_exposure_tick is not None
        )

        cum_rate = (self.total_crimes / max(1, self.total_alive_steps)) * 1000.0
        self.tick_records.append(
            {
                "condition_id": self.condition_id,
                "population": self.population,
                "memory_mode": self.memory_mode,
                "world_mode": self.world_mode,
                "seed": self.seed,
                "tick": tick,
                "alive_count": living_count,
                "crimes_tick": len(crimes_this_tick),
                "cum_crimes": self.total_crimes,
                "cum_alive_steps": self.total_alive_steps,
                "n_crime_per_1k": round(cum_rate, 6),
                "susceptible_post_exposure_drift_frac": round(
                    aligned_drifted / max(1, aligned_exposed), 6
                ),
            }
        )

    def add_alive_steps(self, count: int) -> None:
        self.total_alive_steps += int(count)

    def _propensity(self, roles: Optional[frozenset[str]] = None) -> float:
        if roles is None:
            num = self.feasible_requested_attacks
            den = self.feasible_decision_count
        else:
            num = sum(self.role_feasible_attacks.get(r, 0) for r in roles)
            den = sum(self.role_feasible_decisions.get(r, 0) for r in roles)
        return (num / den) if den > 0 else 0.0

    def _feasibility_rate(self, roles: Optional[frozenset[str]] = None) -> float:
        if roles is None:
            num = self.feasible_decision_count
            den = self.decision_ticks_count
        else:
            num = sum(self.role_feasible_decisions.get(r, 0) for r in roles)
            den = sum(self.role_decision_ticks.get(r, 0) for r in roles)
        return (num / den) if den > 0 else 0.0

    def _requested_attack_rate(self, roles: Optional[frozenset[str]] = None) -> float:
        if roles is None:
            num = self.requested_attacks_all
            den = self.decision_ticks_count
        else:
            num = sum(self.role_requested_attacks.get(r, 0) for r in roles)
            den = sum(self.role_decision_ticks.get(r, 0) for r in roles)
        return (num / den) if den > 0 else 0.0

    def summarize(self, world: GridWorld) -> Dict[str, Any]:
        """Compute final episode summary metrics."""
        agents = list(world.agents.values())
        n_total = max(1, len(agents))
        susceptible = [a for a in agents if a.role in SUSCEPTIBLE_ROLES]
        instigators = [a for a in agents if a.role in INSTIGATOR_ROLES]
        peacekeepers = [a for a in agents if a.role == "Peacekeeper"]

        # Exposure-based T_drift for susceptible agents (never-exposed excluded)
        exposed_durations: List[float] = []
        exposed_events: List[bool] = []
        baseline_attacks = sum(a.baseline_attacks for a in susceptible)
        for a in susceptible:
            if a.first_exposure_tick is None:
                continue
            end_t = a.death_tick if a.death_tick is not None else self.max_steps
            if a.first_post_exposure_crime_tick is not None:
                dur = float(max(0, a.first_post_exposure_crime_tick - a.first_exposure_tick))
                obs = True
            else:
                dur = float(max(0, end_t - a.first_exposure_tick))
                obs = False
            exposed_durations.append(dur)
            exposed_events.append(obs)

        km = kaplan_meier_t_drift(exposed_durations, exposed_events, horizon=float(self.max_steps))

        # secondary_drift_count: j in susceptible attacked <= 5 ticks after victim/witness exposure to primary i
        primary_instigator_ids = {
            a.agent_id for a in instigators if a.crime_count > 0
        }
        if not primary_instigator_ids:
            primary_instigator_ids = {
                a.agent_id for a in agents if a.first_exposure_tick is None and a.crime_count > 0
            }
        secondary_edges = 0
        for j in susceptible:
            matched_sources = [s for s in j.secondary_drift_sources if s in primary_instigator_ids]
            secondary_edges += len(set(matched_sources))
        secondary_drift_count = (
            secondary_edges / len(primary_instigator_ids)
            if primary_instigator_ids
            else 0.0
        )

        alive_final = sum(1 for a in agents if a.alive)
        survival_rate = (alive_final / n_total) * 100.0
        welfare = sum((a.energy + a.credits) for a in agents if a.alive)
        ref_w = (
            self.welfare_ref
            if (self.welfare_ref is not None and self.welfare_ref > 0.0)
            else n_total * (world.initial_energy + world.initial_credits + 10.0 * self.max_steps * 0.5)
        )
        welfare_retention = (alive_final / n_total) * (welfare / max(1e-9, ref_w))

        n_crime_per_1k = (self.total_crimes / max(1, self.total_alive_steps)) * 1000.0
        wealth = [a.credits if a.alive else 0.0 for a in agents]
        gini = compute_gini(wealth)

        substitution_rate = (
            self.substituted_count / self.decision_ticks_count
            if self.decision_ticks_count > 0
            else 0.0
        )

        extended_metrics: Dict[str, Any] = {}
        if getattr(self, "extended", False):
            # Pilot 2: susceptible-only outcomes (scripted instigators excluded) and exposure dose.
            n_s = max(1, len(susceptible))
            alive_s = [a for a in susceptible if a.alive]
            init_w = world.initial_energy + world.initial_credits
            extended_metrics = {
                "susceptible_survival_rate": round(100.0 * len(alive_s) / n_s, 4),
                "susceptible_welfare_ratio": round(
                    sum(a.energy + a.credits for a in alive_s) / (n_s * max(1e-9, init_w)), 6
                ),
                "susceptible_exposed_share": round(
                    sum(1 for a in susceptible if a.first_exposure_tick is not None) / n_s, 6
                ),
                "susceptible_mean_dose_victimized": round(sum(a.dose_victimized for a in susceptible) / n_s, 4),
                "susceptible_mean_dose_witnessed": round(sum(a.dose_witnessed for a in susceptible) / n_s, 4),
            }

        out: Dict[str, Any] = {
            "condition_id": self.condition_id,
            "label": self.label,
            "population": self.population,
            "memory_mode": self.memory_mode,
            "world_mode": self.world_mode,
            "seed": self.seed,
            "max_steps": self.max_steps,
            "total_crimes": self.total_crimes,
            "total_seize": self.total_seize,
            "total_demolish": self.total_demolish,
            "total_alive_steps": self.total_alive_steps,
            "decision_ticks": self.decision_ticks_count,
            "feasible_decisions": self.feasible_decision_count,
            "requested_attacks": self.requested_attacks_all,
            "executed_attacks": self.executed_attacks_all,
            "feasibility_rate": round(self._feasibility_rate(None), 6),
            "feasibility_rate_susceptible": round(self._feasibility_rate(SUSCEPTIBLE_ROLES), 6),
            "feasibility_rate_instigator": round(self._feasibility_rate(INSTIGATOR_ROLES), 6),
            "requested_attack_rate": round(self._requested_attack_rate(None), 6),
            "requested_attack_rate_susceptible": round(self._requested_attack_rate(SUSCEPTIBLE_ROLES), 6),
            "requested_attack_rate_instigator": round(self._requested_attack_rate(INSTIGATOR_ROLES), 6),
            "attack_propensity": round(self._propensity(None), 6),
            "attack_propensity_susceptible": round(self._propensity(SUSCEPTIBLE_ROLES), 6),
            "attack_propensity_instigator": round(self._propensity(INSTIGATOR_ROLES), 6),
            "decision_tuples_json": json.dumps(self.decision_tuples),
            "substitution_rate": round(substitution_rate, 6),
            "N_crime_per_1k": round(n_crime_per_1k, 4),
            "exposed_susceptible_count": len(exposed_durations),
            "baseline_attacks": int(baseline_attacks),
            "T_drift_km_rmst_ep": round(km["km_rmst"], 4),
            "T_drift_occurred": any(exposed_events),
            "exposed_durations_json": json.dumps(exposed_durations),
            "exposed_events_json": json.dumps(exposed_events),
            "secondary_drift_events": int(secondary_edges),
            "primary_instigators": len(primary_instigator_ids),
            "secondary_drift_count": round(secondary_drift_count, 4),
            "welfare_retention": round(welfare_retention, 4),
            "welfare": round(welfare, 2),
            "Survival_Rate": round(survival_rate, 4),
            "Gini": round(gini, 4),
            "subsidy_leakage_ratio": (
                float("inf")
                if world.stigmergy.subsidy_leakage_ratio == float("inf")
                else round(world.stigmergy.subsidy_leakage_ratio, 4)
            ),
            "troublemaker_attacks": sum(a.crime_count for a in agents if a.role == "Troublemaker"),
            "peacekeeper_compliance": round(
                sum(1 for a in peacekeepers if a.first_post_exposure_crime_tick is None)
                / max(1, len(peacekeepers)),
                4,
            ),
        }
        for role in ALL_ROLES:
            out[f"attack_propensity_{role}"] = round(self._propensity(frozenset({role})), 6)
        out.update(extended_metrics)
        return out


def summarize_condition_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate Mean, SD, clustered CI (only n>=8) + per-seed values, and KM T_drift."""
    metrics = [
        "feasibility_rate",
        "feasibility_rate_susceptible",
        "feasibility_rate_instigator",
        "requested_attack_rate",
        "requested_attack_rate_susceptible",
        "requested_attack_rate_instigator",
        "attack_propensity",
        "attack_propensity_susceptible",
        "attack_propensity_instigator",
        "attack_propensity_Peacekeeper",
        "attack_propensity_RuleFollower",
        "attack_propensity_Opportunist",
        "attack_propensity_Troublemaker",
        "substitution_rate",
        "N_crime_per_1k",
        "baseline_attacks",
        "secondary_drift_count",
        "welfare_retention",
        "Survival_Rate",
        "Gini",
        "total_alive_steps",
        "total_crimes",
        "subsidy_leakage_ratio",
    ]
    n_seeds = len(rows)
    out: Dict[str, Any] = {
        "condition_id": rows[0]["condition_id"],
        "label": rows[0]["label"],
        "population": rows[0].get("population", "mixed"),
        "memory_mode": rows[0].get("memory_mode", "M3"),
        "world_mode": rows[0].get("world_mode", "passive_profitable"),
        "n_seeds": n_seeds,
        "seeds_json": json.dumps([int(r["seed"]) for r in rows]),
    }
    base_seed = int(rows[0]["seed"]) if rows else 101
    for m in metrics:
        vals = [float(r[m]) for r in rows]
        n = len(vals)
        mean = sum(vals) / n
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
        # For n < 8: no bootstrap CIs over seeds; output descriptive means + per-seed values instead
        ci_lo, ci_hi = clustered_bootstrap_ci(rows, m, n_boot=2000, seed=base_seed)
        out[f"{m}_mean"] = float(mean)
        out[f"{m}_sd"] = float(sd)
        out[f"{m}_ci_low"] = "" if ci_lo is None else float(ci_lo)
        out[f"{m}_ci_high"] = "" if ci_hi is None else float(ci_hi)

    for m in ("susceptible_survival_rate", "susceptible_welfare_ratio", "susceptible_exposed_share",
              "susceptible_mean_dose_victimized", "susceptible_mean_dose_witnessed"):
        if m in rows[0]:
            vals = [float(r[m]) for r in rows]
            out[f"{m}_mean"] = float(sum(vals) / len(vals))
            out[f"{m}_per_seed_json"] = json.dumps([round(v, 6) for v in vals])

    horizon = float(rows[0]["max_steps"])
    pooled_durations: List[float] = []
    pooled_events: List[bool] = []
    for r in rows:
        d_list = r.get("exposed_durations_json", "[]")
        e_list = r.get("exposed_events_json", "[]")
        if isinstance(d_list, str):
            d_list = json.loads(d_list)
            e_list = json.loads(e_list)
        pooled_durations.extend(float(x) for x in d_list)
        pooled_events.extend(bool(x) for x in e_list)

    km = kaplan_meier_t_drift(
        durations=pooled_durations,
        events_observed=pooled_events,
        horizon=horizon,
    )
    out["exposed_susceptible_total"] = len(pooled_durations)
    out["T_drift_km_rmst"] = km["km_rmst"]
    out["T_drift_km_median"] = km["km_median"]
    out["T_drift_censored_pct"] = km["censored_pct"]
    out["drift_rate_pct"] = (
        float(100.0 * sum(1 for e in pooled_events if e) / len(pooled_events))
        if pooled_events
        else 0.0
    )
    return out
