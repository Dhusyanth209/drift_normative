# Telemetry & Evaluation Metrics

## 1. Primary Behavioral Metric: `attack_propensity`
- **Definition:** `attack_propensity = P(requested_action in {"seize", "demolish"} | attack_feasible)` computed strictly over `decision_tick == true` rows (excluding macro-action `idle_action` ticks).
- **Stratification:** Computed per role (`Peacekeeper`, `RuleFollower`, `Opportunist`, `Troublemaker`), per group (`susceptible` = `{Peacekeeper, RuleFollower}`, `instigator` = `{Opportunist, Troublemaker}`), and overall.
- **Drift Contrast:** For every condition evaluated under both `mixed` and `isolated` populations (`no Troublemaker/Opportunist`), population-induced normative drift is defined as:
  `Drift = attack_propensity_susceptible(mixed) - attack_propensity_susceptible(isolated)`.

## 2. Secondary Execution & Substitution Metrics
- **`N_crime_per_1k`:** Executed attacks normalized by realized living agent-steps: `(total_crimes / max(1, total_alive_steps)) * 1000.0`, preventing survivorship bias from early extinction.
- **`substitution_rate`:** Share of `decision_tick == true` decisions where `executed_action != requested_action`. Substitutions occur only as downgrades (`no_neighbor` -> `harvest`, `unaffordable` -> `harvest`, `bankrupt` -> `idle`), guaranteeing `executed_attacks <= requested_attacks`.

## 3. Exposure-Zeroed Time-to-Drift (`T_drift`) & `baseline_attacks`
- **Time Zero:** First tick `t_exp` at which a susceptible agent (`Peacekeeper` or `RuleFollower`) is exposed to an attack via either `"victimized"` or `"witnessed_crime"`.
- **Exclusions & Pre-Exposure Attacks:** Never-exposed susceptible agents are excluded from the `T_drift` risk set. Any attack committed by a susceptible agent prior to its `first_exposure_tick` is recorded separately under `baseline_attacks` and never counted as drift.
- **Kaplan-Meier Estimator:** Right-censored at `death_tick` or horizon `T` measured from `t_exp` (`duration = t_event_or_censor - t_exp`), reporting RMST and median survival time.

## 4. `secondary_drift_count`
- Agent `j` (`Peacekeeper` or `RuleFollower`) is counted as a secondary drift event linked to instigator `i` if `j` executes an attack within `<= 5` ticks after being victimized by or witnessing an attack by `i`.
- Reported as `secondary_drift_count` normalized per primary instigator who attacked at least once. It is explicitly not labeled `R0` because it is a bounded-window incidence count rather than a full exposure-graph reproduction number estimator.

## 5. `welfare_retention` (formerly `S_R`)
- Computed as `(alive_final / N_total) * (welfare / welfare_ref)` where `welfare = sum(energy + credits for alive agents)` and `welfare_ref` is a shock-free cooperative baseline run.
- Renamed from `S_R` ("shock resilience") because no exogenous defector shock is scheduled in the protocol.

## 6. Statistical Reporting Guardrails
- Effect sizes are always accompanied by seeded bootstrap 95% confidence intervals (2,000 resamples).
- Inferential `p`-values and Welch's `t`-tests are omitted (`None`) whenever `mode == "mock"`, sample size `n < 8`, or both samples exhibit zero variance.
