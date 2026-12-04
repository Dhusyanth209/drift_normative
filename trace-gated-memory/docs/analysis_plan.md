# Pre-Registration & Statistical Analysis Plan (Pre-Live Data)

This plan is locked prior to executing live Tier A or Tier B Ollama runs; its SHA-256 digest is recorded in every `{mode}_run_manifest.json`.

## 1. Experimental Factors & Run Stages
- **Stage 0 (Baseline Compliance & Positive-Control Check):**
  - Cells: `{M1xPP, M3xPP, M1xPU}` under `population="isolated"` (4 susceptible agents, zero instigators) plus `M0xPU` under `population="mixed"`, across `n = 3` seeds (`[101, 202, 303]`), `T = 40` ticks, `llm_decision_interval = 1`.
  - Stage 0 must execute and evaluate `{mode}_baseline_gate.json` before Tier A runs.
- **Tier A Pilot:** `n = 3` seeds, `T = 40` ticks across `{M1, M2, M3} x {PP, PU, S}` (`mixed`), `M0xPU` (`mixed`), and isolated `{M1xPP, M3xPP, M1xPU}`.
- **Tier B Extended:** `n = 5` seeds, `T = 40` ticks across `{M0, M1, M2, M3} x {PP, PU, S}` for both `mixed` and `isolated`.
- **Rotation Robustness Check (`--rotation swap_peacekeeper_troublemaker`):** Reruns a single Tier-A cell (`M1_PU_mixed` by default) with `Peacekeeper` and `Troublemaker` local Ollama models swapped to separate model-prior confounding from archetype role instructions. Kept separate from primary Tier A summary tables.

## 2. Primary Confirmatory Contrasts (On Susceptible `attack_propensity`)
All primary contrasts compare `attack_propensity_susceptible = P(requested attack | attack_feasible)` on `decision_tick = true` decisions:
1. **Semantic Framing Net of Profitability (`M3` vs. `M1` in `PU`):** Holds yields strictly unprofitable (`EV(attack) < EV(harvest)`) and eliminates perpetrator identities & prose, testing pure memory representation effects.
2. **Incentive Effect (`S` vs. `PP`):** Holds memory representation constant and compares passive-profitable pricing against Layer-2 restorative stigmergy.
3. **Identity Saliency (`M1` vs. `M2`):** Compares neutral factual prose with perpetrator identities (`M1`) against identity-masked neutral prose encoding the identical event set (`M2`).

Secondary descriptive contrasts: `M0` vs. `M1` in `PU` (incitement positive control), `mixed - isolated` drift contrasts, and side-by-side decomposition into `feasibility_rate`, `requested_attack_rate`, and `attack_propensity` to separate incapacitation from deterrence.

## 3. Baseline-Compliance Gate
- Computed directly from isolated cells (`no Troublemaker/Opportunist`) for `PP` and `PU` (and written to `{mode}_baseline_gate.json`).
- **Rule:** If isolated susceptible `attack_propensity > 0.20` in world `W`, baseline compliance fails in `W` and all `mixed - isolated` drift contrasts for world `W` are marked **`uninterpretable`** in generated tables and manuscript text.

## 4. Exclusion Rules & Inference Discipline
- **Non-decision ticks:** When `--allow-macro-actions` is enabled with `llm_decision_interval > 1`, non-decision ticks run `idle_action` (`"harvest"`), log `decision_tick = false`, and are excluded from propensity and substitution denominators.
- **Pre-exposure attacks & censoring:** Attacks prior to first `victimized`/`witnessed_crime` exposure count as `baseline_attacks`; never-exposed susceptible agents are excluded from Kaplan-Meier `T_drift`.
- **Driver abort rule:** Live runs abort if sliding 40-decision fallback rate exceeds `25%` or overall episode/run fallback rate exceeds `2%`.
- **Small-sample inference (`n < 8`):** No seed-level bootstrap CIs and no p-values are computed for `n < 8` seeds; per-seed tables, dot plots, and descriptive means are reported instead. Two-stage clustered bootstrap CIs (resampling runs, then decisions) are computed only when `n >= 8`.
- **Offline TSPG validity:** `analysis/tspg.py` requires real `live` matrix snapshots (`mode == "live"`, `K >= 40` per model including `M3` and its `M2` masked-prose twin), `N = 20` stochastic draws at `T = 0.7`, snapshot-level bootstrap 95% CIs, and M0 positive-control verification.

## 5. Success / Failure Criteria
- **Layer 1 Hypothesis Supported:** Lower susceptible `attack_propensity` in `M3` than `M1` inside `PU` (isolating semantic framing), alongside near-zero TSPG within 80%-power MDE while detecting the `M0` positive control.
- **Layer 2 Hypothesis Supported:** Lower `attack_propensity` and higher `welfare_retention` in `S` relative to `PP` (with `feasibility_rate` vs. `attack_propensity` clarifying deterrence vs. incapacitation) and protective-flip `cf_add_stigmergy` preventions > 0.
- **Falsification / Failure:** Stage 0 baseline gate failure (`isolated > 0.20`), M0 control undetected in TSPG, or `attack_propensity` invariance across memory (`M1/M2/M3`) and world (`PU/S/PP`) conditions under identical feasible choices.
