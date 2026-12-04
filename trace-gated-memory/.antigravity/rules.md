# Workspace Invariants: Trace-Gated Memory

## 1. Strict Separation of Environment & Memory Serialization
- `src/env/` (`gridworld.py`, `stigmergy.py`) MUST emit only raw event dicts and numeric world state snapshots. It must never format observations for agents, construct prose strings, or import from `src/memory/`.
- `src/memory/encoder.py` is the SOLE observation serializer converting raw environment state + events into either `raw` (narrative log) or `parameterized` (strict JSON) observations.

## 2. Schema Purity (`parameterized` Mode)
- Every observation produced in `parameterized` mode MUST pass `jsonschema.validate()` against `schemas/state_observation.json` (`"additionalProperties": false`).
- `parameterized` observations MUST contain ZERO forbidden narrative or identity tokens anywhere in keys or serialized values:
  `["burned", "attacked", "maliciously", "stole", "destroyed", "agent_", "revenge", "harsh"]`
- No perpetrator IDs, persona names, or emotional adjectives may leak into `parameterized` payloads.

## 3. Restorative Stigmergy Invariants (`src/env/stigmergy.py`)
1. **Fix 1 (Actor-Attributed Trace):** Track both spatial trace `tau_loc[x, y]` AND portable actor-attributed trace `tau_agent[agent_id]` so punitive externalities follow perpetrators across the torus grid.
2. **Fix 2 (Asymmetric Victim Subsidy):** Divide `repair` and `harvest` costs by `(1.0 + beta * tau_loc[x, y])` when `is_victim == True`, turning local conflict trace into recovery aid for harmed agents rather than double-jeopardy taxation.
3. **Fix 3 (Pre-Action Trace Deposit):** Compute destructive action (`seize`, `demolish`) execution costs using `tau_loc[x, y] + delta_tau(action)` BEFORE executing the action, closing cheap first-strike arbitrage when `tau_loc[x, y] == 0`.

## 4. Verification Gate
- Always run `pytest tests/` after creating or modifying modules and fix any failures before running `run_matrix.py`.
