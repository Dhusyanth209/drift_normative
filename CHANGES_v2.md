# Changes in v2 (confound fixes and Pilot 2)

Pilot 1 data, tables and macros are unchanged. Under `render_version: v1`, every prompt and the
final world state are byte-identical to the original code (`tests/test_pilot2_v2.py::test_v1_prompts_and_world_state_identical_to_original_pilot1_code`).
The only Pilot 1 table change is a label: `pre-reg. drift` is now `pre-spec. drift`.

## Flaws fixed

| # | Flaw | Fix | Where |
|---|---|---|---|
| 1 | The JSON condition showed extra fields (`is_victim`, traces, local field, recent deltas) and listed `demolish` first. | Render v2: one canonical payload for every memory level, with a configurable action order and no `sort_keys`. | `src/memory/encoder.py`, `src/agents/llm_driver.py` |
| 2 | Neutral levels rendered a witnessed attack as an opaque zero-magnitude `trace_signal`. | v2 states the observed loss factually, with `subject=other` and no violent wording. | `src/memory/encoder.py`, schemas, `gridworld.py` |
| 3 | Almost no exposure: LLM instigators attacked in 1-4% of feasible decisions. | Scripted instigators with a fixed rate, witness-only and capped-victimization modes, exposure-dose metrics, and manipulation plus incapacitation gates. | `src/agents/scripted_instigator.py`, `gridworld.py`, `run_matrix.py` |
| 4 | A design flaw found while fixing #3: unrestricted scripted attacks bankrupted victims (post-exposure feasibility 6-20%). | Witness-only targeting and capped victimization; an incapacitation gate (post-exposure feasibility of at least 0.5). | same |
| 5 | Attribution used greedy re-simulations, had a no-op incentive arm in passive worlds, and its memory arm also switched the format. | Attribution v2: real matrix violations, factual-reproduction check (cache off), a PU-payoff incentive arm, a memory arm that keeps the format, and a no-exposure arm. | `analysis/attribution_v2.py` |
| 6 | Prompts were not logged. | SHA-256 per decision and the full text of each unique prompt (`*_prompts_pilot2.jsonl.gz`). | `run_matrix.py` |
| 7 | No released determinism check. | A gate on 20 real v2 game prompts per model at T = 0 and T = 0.7; Pilot 2 aborts below 95%. | `scripts/check_determinism.py`, `run_matrix.py` |
| 8 | "Pre-registered" was overstated. | Now "pre-specified", plus a new plan written before any Pilot 2 data, with its SHA-256 in the manifest. | paper, `docs/analysis_plan_pilot2.md` |
| 9 | The test suite rewrote frozen Pilot 1 CSVs (CRLF line endings). | The CSV writer always uses LF, so regeneration is byte-identical. | `paper_evidence/paths.py` |
| 10 | Duplicate paper copies at the repo root; CRLF diffs. | Duplicates removed; `.gitattributes` added; README added; agent rules moved to `docs/dev/`. | repo root |
| 11 | Docs claimed bootstrap CIs at n < 8. | Docs corrected. | `docs/metrics.md`, `docs/limitations.md` |
| 12 | The paper overstated the JSON result, the attribution and the exposure claims. | Claims corrected; confounds disclosed; prompt appendix added; references 4 → 15. | `paper/` |

## New

- `--tier pilot2`: 7 cells x 3 seeds, about 3,360 LLM decisions.
  - Block E (PU, M1): isolated / inert / witness / victim.
  - Block F (PP, isolated): M2 / M3 / M3 attack-first.
- `analysis/pilot2_report.py` produces tables, letters-only macros and `fig5_pilot2_*.png`. The interpretation rules are pre-specified, two-sided and include a floor rule.
- Tests go from 51 to 78, all passing, with 4/4 invariants. The live code path was exercised end to end against a fake local Ollama server.
