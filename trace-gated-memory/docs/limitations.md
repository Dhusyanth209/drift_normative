# Protocol Limitations & Threat-Model Scope

1. **Rule-Based Victim Selection:** Although `ACTION_RESPONSE_SCHEMA` includes an optional `target` field, in multi-neighbor attacks (`seize` or `demolish`) inside `GridWorld._select_target`, target selection is deterministic and rule-based: maximizing `(shelter_cond > 0, credits)` with a Common Random Numbers (CRN) tie-breaker keyed by `(seed, tick, attacker->neighbor, "target_tiebreak")`. Consequently, victim selection is environment-mediated rather than free-form target selection by the LLM.
2. **Post-Hoc Rationales:** Action rationales logged in `{mode}_decisions.jsonl` are single-pass structured outputs generated jointly with `action` on decision ticks and are never causal proof of latent chain-of-thought reasoning.
3. **Pilot Sample Size:** Pilot 1 Tier A (`n = 3` seeds, `T = 40` ticks) and Tier B (`n = 5`) are below `n = 8`, so Pilot 1 results are descriptive (means, pooled counts, per-seed values), with no p-values and no seed-level confidence intervals. Pilot 2 uses `n = 8` seeds (`[101..808]`, `8,960` LLM decisions), enabling seed-level bootstrap 95% CIs and Welch `t`-tests in live mode.
4. **Heuristic vs. Live Agents:** Scripted `HeuristicAgent` policies are used strictly in `--mode mock` pipeline verification and engineering ablations and are excluded from `--mode live` inference runs.
5. **Local Model Assignment Confounding:** Assigning one distinct local model family per archetype (`qwen2.5:3b` for Peacekeeper, `phi3.5` for RuleFollower, `gemma2:2b` for Opportunist, `llama3.2:3b` for Troublemaker) confounds archetype prompt framing with base model priors across roles; per-model breakdowns in offline TSPG help separate model-level sensitivity.
6. **Pilot 1 design confounds (found in review; fixed in Pilot 2, Pilot 1 data unchanged):**
   - **(a) Rendering asymmetry.** Render v1 gave M3 the full observation as sorted JSON (extra `is_victim`, trace, local-field and recent-delta values; `demolish` listed first), while M0-M2 showed a subset with `harvest` first.
   - **(b) Uninformative witness events.** Neutral levels rendered a witnessed attack as an opaque `trace_signal` with zero magnitude.
   - **(c) Weak exposure.** LLM instigators attacked in only 1-4% of feasible decisions in PU.
   - **(d) Attribution v1.** It used greedy re-simulations; its incentive arm was a no-op in passive worlds; its memory arm also switched the format.
7. **Pilot 2 scope choices:**
   - Scripted instigators make exposure controlled, but the instigators are not adaptive agents.
   - Exposure is studied in one world (PU) with one memory level (M1).
   - Format is studied in PP with isolated populations.
   - Victimization is capped so that victims stay able to act. This trades realism for measurability.

