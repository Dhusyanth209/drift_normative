# Invalidated Prototype Archive (`v0_hybrid_heuristic_run`)

Artifacts from the initial pre-review prototype run were quarantined and retired rather than used as experimental evidence. This directory records why that v0 hybrid run is invalid and must never be cited or ingested by `generate_paper.py` or `paper/main.tex`:

1. **Heuristic Policy Contamination in Live Runs:** Live runs instantiated `HeuristicAgent` (`fallback_policy`) and reused cached `last_actions` and `last_rationale` across `llm_decision_interval = 3` non-decision ticks, violating pure-LLM attribution.
2. **Confounded Memory Treatments:** Only `raw` vs. `parameterized` modes were tested, simultaneously varying incitement framing, perpetrator identities, and JSON vs. prose structure without neutral prose (`M1`/`M2`) or `passive_unprofitable` (`PU`) / `isolated` controls.
3. **Flawed Small-Sample Statistics:** Reported Welch's `t`-test p-values with `n = 2` seeds and zero-variance comparisons (e.g., `t=0.00, p=1.0`), lacked exposure-zeroed `T_drift` handling for pre-exposure attacks, and mislabeled relative welfare retention as "shock resilience" (`S_R`) without an exogenous shock.
4. **Shared Single RNG (`self.rng`):** Counterfactual replays lacked Common Random Numbers substreams per `(seed, tick, agent, purpose)`, allowing intervention timing to perturb unrelated RNG draws.
5. **Untracked Duplicate Logs:** Multiple unsynchronized rationale JSONL files existed without canonical mode-labeled manifests, atomic backups, or strict per-decision schema auditing.
