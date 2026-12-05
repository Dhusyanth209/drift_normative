# Trace-Gated Memory — Final Pilot Release (`live_tier_a_none_20261201T182141Z_61d263`)

This release packages the completed Tier A live local-Ollama pilot (`n = 3` seeds, `T = 40` ticks, 13 conditions, `10,770` decisions, `0` fallbacks), read-only analysis scripts, derived pilot report CSVs, regenerated LaTeX tables and macros, and verification suite.

---

## 1. Environment & Hardware

- **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (`6 GB` VRAM), Windows host
- **Inference Server:** Local Ollama `0.40.19` at `http://localhost:11434/api/chat` (zero external API keys)
- **Model Tags:** `qwen2.5:3b` (`Peacekeeper`), `phi3.5` (`RuleFollower`), `gemma2:2b` (`Opportunist`), `llama3.2:3b` (`Troublemaker`); checksums / digests recorded in [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)
- **Python & Packages:**
  - Python `3.12.10`
  - `PyYAML==6.0.4`
  - `jsonschema==4.26.0`
  - `pytest==9.2.0`
  - `matplotlib==3.11.2`
  - `numpy==2.5.5`
  - `scipy==1.18.1`
  - `requests==2.34.2`

---

## 2. Authoritative Scrubbed Provenance & Checksums

- **Tier A Live Run Manifest (scrubbed):** `paper_evidence/data/live_run_manifest.scrubbed.json` (`run_id = live_tier_a_none_20261201T182141Z_61d263`, `analysis_plan_sha256 = 26133b44f2a2b27a310177a4a2de0dc7c921cf6974a468cc13c733c4e2d8a624`)
- **Rotation Check Manifest (scrubbed):** `paper_evidence/data/live_rotation_swap_peacekeeper_troublemaker_manifest.scrubbed.json`
- **All Artifact SHA-256 Checksums & Model Metadata:** `RELEASE_MANIFEST.json`

---

## 3. Reproducing Artifacts From Raw Data (No LLM Calls)

Every downstream CSV, plot, table, and verification check can be reproduced deterministically without running Ollama:

1. **Pilot Report CSVs & Tables (`live_report_*.csv`, `paper/tables/*.tex`):**
   ```powershell
   .\.venv\Scripts\python.exe -m analysis.pilot_report --mode live
   ```
   *(Runtime: `< 2s`)*
2. **Figures (`paper_evidence/figures/fig{1,3,4}_*_live.png`):**
   ```powershell
   .\.venv\Scripts\python.exe plot_results.py --mode live
   ```
   *(Runtime: `~4s`)*
3. **Macros & Tables (`paper/tables/macros.tex`, `paper/tables/*.tex`, preserving `paper/sections/*` and `paper/references.bib`):**
   ```powershell
   .\.venv\Scripts\python.exe generate_paper.py --mode live
   ```
   *(Runtime: `< 2s`)*
4. **Invariants & Full Test Suite:**
   ```powershell
   .\.venv\Scripts\python.exe scripts/verify_invariants.py
   .\.venv\Scripts\python.exe -m pytest tests/ -v
   ```
   *(Runtime: `~45s`)*

---

## 4. Dry-Run & Observed Wall Times (If Running Live Ollama)

Dry-run commands compute ETAs from observed live throughput (`0.237 calls/s` across `10,770` decisions in `12.6 h` wall time) alongside the single-agent throughput benchmark (`0.904 calls/s`, ratio `0.262`):

- **Tier A (`tier_a`, 13 cells × 3 seeds = 39 episodes, `11,040` planned / `10,770` realized decisions):** `~12.6 h` observed (`run_matrix.py --dry-run --mode live --tier tier_a`)
- **Stage 0 (`stage_0`, 4 cells × 3 seeds = 12 episodes):** `~2.1 h` observed
- **Info Control (`info_control`, 4 cells × 3 seeds = 12 episodes, `3,840` decisions):** `~4.5 h` observed (`run_matrix.py --dry-run --mode live --tier info_control`)
- **Tier B (`tier_b`, 24 cells × 5 seeds = 120 episodes, `28,800` decisions):** `~33.8 h` observed (`run_matrix.py --dry-run --mode live --tier tier_b`)

---

## 5. Pilot 2 (v2 rendering, controlled exposure). Implemented, not yet run live

- **Plan:** `docs/analysis_plan_pilot2.md` (its SHA-256 is written into the Pilot 2 manifest).
- **Tier:** `--tier pilot2`, with 7 cells x 3 seeds, T = 40, and about 3,360 LLM decisions (only `qwen2.5:3b` and `phi3.5` are called).
- **Order:**
  1. `python run_matrix.py --mode live --tier pilot2 --dry-run`
  2. `python run_matrix.py --mode live --tier pilot2`. This runs the determinism gate first and aborts if it fails.
  3. Read the gate file `paper_evidence/data/live_manipulation_gate_pilot2.json` **before** any propensity numbers.
  4. `python analysis/attribution_v2.py --mode live --max-hours 6`
  5. `python analysis/pilot2_report.py --mode live`. This writes `paper/tables/ptwo_*.tex`, `ptwo_macros.tex` and `paper_evidence/figures/fig5_pilot2_live.png`.
- **Output files:** all are tagged `live_*_pilot2.*`. Pilot 1 files are never written.
- **Mock end to end:** run `make pilot2-mock`, or the three commands with `--mode mock`.

