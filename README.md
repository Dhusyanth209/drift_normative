# Trace-Gated Memory: Instruction Framing, Exposure and Incentives in Small-LLM Multi-Agent Aggression

R Dhusyanth, Amrita Vishwa Vidyapeetham, Chennai

This repository holds the code, data and paper for a study of when small, locally hosted LLM
agents (2-4B parameters, run through Ollama with no API keys) attack their peers in a
resource-scarce grid world. It separates three factors:

- explicit retaliatory framing in memory;
- exposure to peers' violence;
- the incentive structure of the world.

It tests two defences:

- **Layer 1:** typed memory records.
- **Layer 2:** restorative stigmergy, meaning perpetrator-attributed taxes plus escrow-bounded victim restitution.

## Layout

| Path | What it is |
|---|---|
| `trace-gated-memory/` | Code, configs, tests, data (`paper_evidence/`) and the paper source (`paper/`). **Single source of truth.** |
| `trace-gated-memory/docs/analysis_plan.md` | Pre-specified plan for Pilot 1 (SHA-256 in the Pilot 1 manifest). |
| `trace-gated-memory/docs/analysis_plan_pilot2.md` | Pre-specified plan for Pilot 2, fixed before any Pilot 2 data. |
| `research_paper_tex_files/` | Overleaf mirror of `trace-gated-memory/paper/`. Regenerate it; do not edit it by hand. |
| `images_and_proofs/`, `other_paper_information/` | Exported figures, evidence CSVs and verification outputs for reviewers. |

## Pilot 1 (completed, frozen)

- Run `live_tier_a_none_20261201T182141Z_61d263`: 3 seeds, 40 ticks, 13 conditions, 10,770 decisions, 0 fallbacks.
- The data are read-only.
- Rebuild every Pilot 1 table and figure from the raw logs, without LLM calls:

```bash
cd trace-gated-memory
python -m analysis.pilot_report --mode live
python plot_results.py --mode live
python generate_paper.py --mode live
python scripts/verify_invariants.py && python -m pytest tests/
```

## Pilot 2 (implemented; to be run live)

Pilot 2 removes three confounds found in Pilot 1:

1. **Matched rendering (`render_version: v2`).** Every memory level shows the model the same
   fields in the same action order.
   - Under v1, the JSON condition also exposed `is_victim`, traces and local-field values, and
     listed `demolish` first.
   - v1 remains available and is tested to be byte-identical to Pilot 1.
2. **Informative neutral events.** v1 rendered a witnessed attack as an opaque `trace_signal`.
   v2 states the observed loss factually, with no violent wording, and marks it `subject=other`.
3. **Controlled exposure.** Scripted instigators attack at a fixed rate. There are two exposure forms:
   - witness-only: instigators attack each other;
   - capped victimization.

   A manipulation gate and an incapacitation gate are checked before any outcome is read.

It also logs every prompt (SHA-256 plus the full text), adds a determinism gate on real game
prompts, and adds attribution v2 (real matrix violations, a true incentive arm, and a memory arm
without a format change).

```bash
cd trace-gated-memory
python run_matrix.py --mode live --tier pilot2 --dry-run      # 7 cells x 8 seeds, 8,960 decisions, ~10.5 h ETA
python run_matrix.py --mode live --tier pilot2                # runs the determinism gate first
python analysis/attribution_v2.py --mode live --max-hours 6
python analysis/pilot2_report.py --mode live                  # tables -> paper/tables/ptwo_*.tex
```

Run everything end to end in mock mode with `make pilot2-mock` (no Ollama needed).

## Requirements

- Python 3.12; packages in `trace-gated-memory/requirements.txt`.
- Ollama with `qwen2.5:3b` and `phi3.5` for Pilot 2; `gemma2:2b` and `llama3.2:3b` as well to reproduce Pilot 1.
- Pilot 1 ran on an NVIDIA RTX 3050 laptop GPU (6 GB).
