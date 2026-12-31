# Plan: Finish MedAgentX to a Publishable Paper
Date: 2026-12-31
Builds on: `specs/2026-12-28-research-grade-evaluation-design.md` (approved) and `plans/2026-12-28-research-grade-evaluation-plan.md`.

## 1. Problem statement
Acute-care clinicians need decision support that does not hallucinate, does not recommend contraindicated
treatment, and says "I don't know" when evidence or image quality is poor. MedAgentX is a training-free,
local-CPU framework with a fail-closed imaging tier and a four-agent loop (planner, retriever, verifier,
reasoner) governed by a composite confidence score `C_total` and a 12-action router (ACMR).
Paper claim to be tested: under the same small open model, ACMR gives better-calibrated confidence,
better selective accuracy (answer vs abstain), and lower token cost than fixed RAG and multi-agent baselines.

## 2. Where the project stands (verified 2026-12-31)

| Area | State | Evidence |
|---|---|---|
| ACMR prototype (rule-based) + multimodal fail-closed tier | Done | `src/agents`, `src/orchestrator`, `src/multimodal`; 122 prototype tests |
| Research stack (datasets, embed, FAISS index, 8 systems, 6 ablation flags, replay, stats, runner) | Code done, unit-tested | `src/research/*`, `tests/research/*` |
| Defects (is_correct always 1, delta_c, QC bypass, tokens, timeout) | Fixed (commit d780550) | `tests/regression/test_known_defects.py` |
| Public data | Downloaded to `C:\medagentx_data` | MedQA 1273 test, PubMedQA 1000, MedMCQA 4183 val, textbooks 125,847 chunks, NIH CXR shard 0, VQA-RAD parquet |
| LLM | Qwen2.5-3B-Instruct Q4_K_M GGUF + llama.cpp present; server not running | `C:\medagentx_data\models`, `llama` |
| Retrieval index | **52% built** (65,536 / 125,847 chunks, 16 shards). Build was interrupted | `C:\medagentx_data\index\shards` |
| Text-benchmark results | **None.** No `research/evaluation_results/runs/` | run directory absent |
| Dev tuning of `high`/`low` thresholds | Not run | no `acmr_tuned.json` |
| Imaging external validation | Smoke only: 80 NIH images (20 dev / 60 test), 12 pneumothorax positives, AUROC 0.79 [0.61, 0.92] | `C:\medagentx_data\smoke_imaging.json` |
| Paper `main.tex` | Framework + protocol; no text-benchmark results (honest) | `paper/README.md` |
| `main_full_results.tex` | Draft, does not compile without runs | |
| README | **Still states invalid numbers** (88.2% acc, ECE 0.0378, 80.7% token cut, 122 passing). They came from the old runner that scored every answer correct | `README.md` §7 |
| Project report (college format) | Spec written, front matter has TODOs that need the authors | `REPORT_SPEC.md` |
| Env | `.venv` has torch, faiss, sentence-transformers, torchxrayvision, datasets. Global `python` lacks several of them, so always use `.venv\Scripts\python.exe` | |

Hardware: i7-1360P (16 threads), 15.7 GB RAM, no GPU, 390 GB free. Measured llama.cpp prefill about 60-80 tok/s on short prompts.

## 3. Risks that decide the plan
1. CPU throughput. A full 8-system pass on one item is several minutes. 3 benchmarks x 300 items may be days. Size n from a timed pilot, not a guess.
2. A 3B model may be near chance on MedQA (about 40-50%). The paper reports what the data shows. The contribution may then be calibration, selective accuracy and cost.
3. Imaging evidence is thin (12 positives). Needs more NIH shards and per-finding positives.
4. Safety claims (contraindication blocking) have no empirical clinical evidence. They can only be reported as software verification on stress cases.
5. README and docs still contradict the honest paper.

## 4. Phases

### P0. Baseline and environment (hours)
- P0.1 Full `pytest` with `.venv` python. Record pass count (README says 122; research tests add more).
- P0.2 Resume index build (`scripts/research/build_index.py`, resumable). About 60k chunks left.
- P0.3 Start `llama-server` on 8081 with the Qwen2.5-3B GGUF. Record llama.cpp build and model sha256.
- P0.4 Create branch `feature/finish-publication`.

### P1. Timed pilot (gate for sizing)
- Run `run_eval.py --benchmark medqa --split dev --n 20 --systems all`. Measure seconds per item per system, tokens, accuracy vs chance (25%).
- Gate: accuracy above chance, no crashes, retrieval returns the source passage for probes. If it fails, stop and debug (`systematic-debugging`).
- Output: decided n per benchmark and a run-time estimate, shown to the user before the long run.

### P2. Dev tuning (no test data touched)
- Probe run on dev with `force_rounds=2` (about 100-150 items), then `tune_acmr.py` (min coverage 0.80). Freeze `acmr_tuned.json` before any test run.

### P3. Main runs (background, resumable, item-major)
- MedQA test, PubMedQA, MedMCQA at the n chosen in P1, seed 42, systems B0-B5, B7, ACMR.
- Ablations come from offline replay of ACMR probe records (no extra LLM calls), except those that change retrieval; check which ones need re-runs.
- Extra seeds only where the pipeline is stochastic (temperature 0, so mainly item sampling).

### P4. Imaging
- Download further NIH test shards, evaluate TorchXRayVision on at least 40 positives for each of Pneumothorax, Pneumonia, Effusion, Cardiomegaly (and Edema if available). Dev/test split by patient, thresholds from dev only.
- Report the rule-based fallback separately. Keep the 122-case fail-closed stress set, labelled as software verification.

### P5. Safety/software verification (small)
- Stress cases: corrupted image, missing file, VLM timeout, contraindication scenarios from the README matrix. Report pass counts as software tests, not clinical outcomes.

### P6. Results to paper
- `make_results.py` writes `paper/generated/*`. Rewrite `main.tex` results, abstract, contributions and limitations from generated macros only. Compile with `pdflatex` (MiKTeX present) with zero undefined references.
- Decide `main.tex` (conference) vs `main_full_results.tex` (journal-length) after results exist.
- Finish `references.bib` hygiene (remove SEMA-RAG as a baseline claim; fix PubMedQA entry).

### P7. Independent audit
- Fresh agent recomputes every number in the PDF from raw JSONL and the manifest. No access to writer notes. Fix every mismatch.

### P8. Repo and report hygiene
- README: replace §7 with generated numbers or remove it. Fix test-count badge. Remove "camera-ready" and readiness scores.
- Reconcile `PROJECT_AUDIT.md`, `FINAL_*` docs. Keep `reproduce_all.py` working end to end.
- College project report from `REPORT_SPEC.md`: needs institution, roll numbers, degree, certificate text from the authors.

## 5. Agent roles (ECC agents in `.kiro/agents`)
| Phase | Agent |
|---|---|
| Plan review | `planner`, `architect` |
| Any new code or test | `tdd-guide` (red, green, refactor) |
| After code | `python-reviewer`, `code-reviewer` |
| Run failures | `build-error-resolver`, `performance-optimizer` (throughput) |
| Safety stress cases | `security-reviewer` |
| Paper numbers | independent audit agent in P7 |
Skills: `test-driven-development`, `systematic-debugging`, `verification-before-completion`, `python-testing`, `deep-research` (citation checks), `finishing-a-development-branch`.

## 6. Decisions needed from the user
1. Total compute time you accept (P3 may take 1-3 days of continuous CPU). The pilot gives the exact estimate.
2. Target venue (workshop / IEEE BHI / JBHI). Decide after results unless you have one.
3. Report front-matter fields (college, roll numbers, degree, academic year).
4. Whether the machine may run at high CPU for long periods and stay awake.

## 7. Done means
- `.venv\Scripts\python.exe -m pytest -q -p no:deepeval` all green.
- Every number in the paper PDF has a raw JSONL or JSON behind it; audit shows zero unexplained mismatches.
- README has no figure that lacks a result file.
- `reproduce_all.py` regenerates results and tables.

## 8. Update 2026-12-31 (PC is not always on): session-based execution

Constraint: the PC cannot stay on for days. The run is therefore split into restartable sessions.

- Every finished (system, question) pair is written to `research/evaluation_results/runs/*.jsonl` immediately. A shutdown loses at most the question in progress.
- `scripts/research/run_session.ps1 -Minutes N` starts the LLM server if needed, works through the job queue for N minutes, stops the server, and regenerates tables. Rerunning it continues where it stopped. Verified: a 5-minute test resumed at question 21 and added 3 questions.
- Growing n keeps the earlier questions (guard test `test_sample_prefix_stable_when_n_grows`), so finished work is reused.
- Queue is breadth first: MedQA 40, PubMedQA 30, MedMCQA 30 on B0/B1/B7/ACMR; then B2-B5 on the same items; then MedQA 100, PubMedQA 60, MedMCQA 60; then B2-B5 on those.
- Measured speed without other load: about 1.3 min per question for B0+B1+B7+ACMR, about 0.85 min for B2-B5.

| Queue stage | Questions | Approx. CPU time |
|---|---|---|
| 1. B0/B1/B7/ACMR, small n (MedQA 40, PubMedQA 30, MedMCQA 30) | 100 minus the 23 done | about 2 h |
| 2. B2-B5 on the same items | 100 | about 1.5 h |
| 3. B0/B1/B7/ACMR, larger n (100 / 60 / 60) | 220 minus stage 1 | about 3 h |
| 4. B2-B5 on the larger set | 220 | about 3 h |

Rules while sessions are running:
- Tables use only questions that every listed system finished. Stop each stage at a job boundary before building the paper, or the common set shrinks to the slowest system.
- Do not change `force_rounds`, the model, or the index between sessions. Results must come from one configuration.
- After the last session: run `make_results.py`, rewrite the pilot prose in `main.tex` (it quotes n=20 numbers), threshold-tune on dev if time allows, rebuild the PDF, run the independent audit.

Optional accelerator (not built): a free Kaggle or Colab GPU session runs in the cloud without the PC and would finish the full protocol in a few hours. It needs the user's own account and has not been tested from here.
