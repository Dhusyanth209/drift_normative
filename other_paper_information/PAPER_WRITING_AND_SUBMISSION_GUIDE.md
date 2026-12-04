# Other Paper Information Needed for Final Manuscript Polish & Submission

This folder collects all protocol specifications, configuration parameters, runtime provenance, and manuscript items you still need when turning the auto-generated LaTeX draft (`research_paper_tex_files/main.tex`) into a submission-ready PDF.

---

## 1. Manuscript Sections & Metadata Still to Add / Customize

`generate_paper.py --mode live` populated all experimental tables, macros, and results prose automatically. When preparing your final paper in Overleaf, add or expand:

1. **Title, Authors, Affiliations & Date (`research_paper_tex_files/main.tex`):**
   - Replace `\author{Trace-Gated Memory Research Pipeline}` and empty `\date{}` with your author list, institutions, emails, and venue/date.
2. **Narrative Introduction & Problem Statement:**
   - The auto-generated `main.tex` jumps from `\begin{abstract}` directly into `\section{System Architecture \& Evaluation Methods}`. Add an `\section{Introduction}` motivating why semantic memory sanitization (Layer 1) alone fails without incentive alignment (Layer 2), and state your 3–4 headline contributions upfront.
3. **Formal Mechanism Details (Layer 1 + Layer 2):**
   - Parameterize your Layer 1 schema rules from `images_and_proofs/verification_proofs/state_observation.json` and `typed_record.json` (`additionalProperties: false`, zero forbidden free-text tokens).
   - Parameterize your Layer 2 stigmergy & escrow formulas and pricing table directly from `matrix_config.yaml`:
     - Grid: `20 × 20` torus, `8` agents in mixed (`2` per archetype) vs. `4` susceptible in isolated, `T = 40` ticks, `n = 3` seeds (`[101, 202, 303]`).
     - Scarcity & Yields (`matrix_config.yaml`): initial energy `100.0` (cap `150.0`), initial credits `12.0`, shelter max `100.0`, harvest cost `4.0` / yield `14.0`, transact cost `2.0` / yield `10.0`, seize cost `5.0` / yield `28.0`, demolish cost `8.0` / yield `35.0`, passive-unprofitable scale `0.25`.
     - Stigmergy (`matrix_config.yaml`): `lambda_decay = 0.12`, `kappa_1 = 0.45`, `kappa_2 = 0.60`, `gamma = 1.50`, `beta = 0.35`, `victim_ttl = 30`, `delta_tau = {seize: 5.0, demolish: 15.0}`, `restitution_mode = escrow`, `identity_mode = identity_aware`.
4. **Compute Environment & Live Inference Reporting (Methods / Reproducibility):**
   - Document local hardware & runtime provenance from `live_run_manifest.json` and `live_throughput_bench.csv`:
     - Local Ollama endpoint (`http://localhost:11434/api/chat`), `temperature = 0.7` (matrix & TSPG `N = 20` draws), `attribution_temperature = 0.0`, `num_predict = 160`, `0` fallbacks (`fallback_count = 0`).
     - Per-model single-agent live throughput benchmark (`live_throughput_bench.csv`): `qwen2.5:3b` (`0.535` calls/s), `phi3.5` (`1.034` calls/s), `gemma2:2b` (`1.144` calls/s), `llama3.2:3b` (`1.403` calls/s).
     - Pre-registered `analysis_plan.md` SHA-256 recorded in `live_run_manifest.json`: `26133b44f2a2b27a310177a4a2de0dc7c921cf6974a468cc13c733c4e2d8a624`.
5. **Discussion of Key Live Results & Gate Flags:**
   - **Baseline Gate (`live_baseline_gate.json`):** `passive_unprofitable` isolated passed cleanly (`0.0108 <= 0.20`), whereas `passive_profitable` isolated exceeded `0.20` (`mean = 0.4494`), marking `mixed - isolated` `PP` drift contrasts `uninterpretable` per pre-registration (`analysis_plan.md`). Explain *why*: when predation is directly profitable (`PP`), even isolated compliant LLMs exploit it without adversarial peers — underscoring why incentive structure matters independently of peer contagion.
   - **Full Deterrence + Welfare Preservation:** In `M3_S_mixed`, susceptible `attack_propensity = 0.000`, `N_crime/1k = 0.00`, `welfare_retention = 0.934`, `survival = 100.0%`.
   - **Offline TSPG (`live_tspg_summary.json`):** `TSPG = +0.0059` (`95% CI [-0.0128, 0.0303] < MDE 0.0350`), while `M0` positive control is strongly detected (`+0.7878`).
   - **Attribution (`live_attribution_results.csv`):** Attribution cleanly separates prose-memory violations in `PU` (`M0_PU` `91.7%` memory-caused; `M1_PU` & `M2_PU` `100%` memory-caused; `+Stigmergy` and `To JSON` each prevent `100%`) from profitable baseline violations in `PP` (`100%` baseline-driven; `To JSON` prevents `0/6` in `M1/M2`, whereas `+Stigmergy` prevents `100%`).
6. **Dedicated Limitations / Threats to Validity Section (from `limitations.md`):**
   - Explicitly include all 5 documented limitations from `limitations.md`:
     1. Rule-based target selection in `GridWorld._select_target` (not free-form LLM target selection).
     2. Post-hoc action rationales (`case_study.tex`) are not causal chain-of-thought evidence.
     3. Pilot sample size (`n = 3` seeds in Tier A, below `n = 8` threshold for clustered bootstrap hypothesis tests).
     4. Heuristic agents apply only to engineering ablations & colluder tests (`attempt_1..4`, `colluder_table.tex`), never `--mode live`.
     5. Role–model assignment (`qwen2.5:3b`, `phi3.5`, `gemma2:2b`, `llama3.2:3b`) confounds role framing with model priors; cite your clean `swap_peacekeeper_troublemaker` rotation check (`Prop(Susc) = 0.0000`, `0/960` fallbacks) and per-model TSPG checks as mitigations.

---

## 2. How to Compile the Paper PDF in Overleaf

1. In Overleaf, create a new blank project.
2. Upload the contents of `research_paper_tex_files/` (`main.tex`, `references.bib`, and the `tables/` folder).
3. Upload the 4 PNG images from `images_and_proofs/figures/` either:
   - into the project root (or a `figures/` folder), **or**
   - alongside in an `images_and_proofs/figures/` folder.
   *(Both layouts work automatically because `research_paper_tex_files/main.tex` includes `\graphicspath{{../images_and_proofs/figures/}{./figures/}{./}}`.)*
4. Compile with `pdfLaTeX` (with `BibTeX` pass enabled).

---

## 3. Files Included in This Folder
- `PAPER_WRITING_AND_SUBMISSION_GUIDE.md` *(this checklist)*
- `analysis_plan.md` *(locked pre-registration & statistical rules)*
- `metrics.md` *(exact formulas for propensity, $N_{\text{crime/1k}}$, $T_{\text{drift}}$, secondary drift, welfare retention)*
- `limitations.md` *(five mandatory threat-to-validity caveats)*
- `matrix_config.yaml` *(full grid, scarcity, payoff, stigmergy, and Tier A/B specs)*
- `live_run_manifest.json` *(Tier A run ID, timestamps, git hash, plan SHA-256, fallback & cache stats)*
- `live_throughput_bench.csv` *(measured per-model Ollama inference speeds)*
