# Plan: Research-Grade Evaluation
Spec: docs/superpowers/specs/2026-12-28-research-grade-evaluation-design.md
Date: 2026-12-28

## Finding that changes scope (from code review, 2026-12-28)
- `scripts/build_embeddings.generate_dense_vector` is a SHA-256 hash, not a semantic embedding.
- B0/B1/B2/B7 return template text with fixed confidences (0.50/0.70/0.78/0.75). They never answer a question.
- The retrieval corpus is two small guideline JSON files.
- The existing ACMR code (planner/retriever/verifier/reasoner) is rule-based over that corpus.
Consequence: real benchmarks need a new evaluation stack (`src/research/`) that reuses the ACMR router and C_total formula but feeds them real signals (semantic retrieval scores, LLM answer probabilities, verifier agreement). Existing prototype code and its 122 tests stay untouched and green.

## Pre-flight
- [x] Spec approved ("approved, all recommended")
- [ ] Branch `feature/research-eval` created
- [ ] Baseline `pytest -q` = 122 passed

## Phase 0: Environment
0.1 Install Python deps: `datasets sentence-transformers statsmodels torchxrayvision faiss-cpu llama-cpp-python` or Ollama (fallback order in spec D1).
0.2 Install Ollama; pull `qwen2.5:3b-instruct` (fallback `llama3.2:3b`). Verify `ollama run` answers a prompt. Record version.
0.3 Timing test: tokens/s, embedding items/s. Decide n per benchmark from measured throughput.

## Phase 1: Defects (bug-fix TDD: failing test, fix, revert-fail, restore)
1.1 `is_correct` always 1 -> replaced by `src/research/scoring.py` (answer-letter / yes-no-maybe matching). Test: `tests/research/test_scoring.py`.
1.2 `query_patient` delta_c hardcoded 0.0. Test: `tests/test_patient_engine.py::test_delta_c_tracked`.
1.3 Missing image path passes QC. Test: `tests/test_ingestion_qc.py::test_missing_path_rejected`.
1.4 Token counting by whitespace -> tiktoken `cl100k_base` (documented as approximation). Test in `tests/research/test_tokens.py`.
1.5 VLM timeout default 180 -> 30 s. Test in `tests/test_vision_engine.py`.

## Phase 2: Data
2.1 `scripts/research/download_data.py`: MedQA-USMLE (4-option), PubMedQA PQA-L, MedMCQA dev, MedRAG textbooks corpus, VQA-RAD (present), CXR with labels (openly downloadable only). Writes `data/research/MANIFEST.json` with source URL, revision, sha256, row counts, license.
2.2 `src/research/datasets.py` loaders returning a common `Item(id, question, options, answer, context)`; fixed-seed sampling. Test: sampling is deterministic and stratification-free.
2.3 Leakage test: no test question text appears in the retrieval corpus index.

## Phase 3: Retrieval stack
3.1 `src/research/embed.py`: sentence-transformers (BGE-small or MiniLM, chosen by timing) with disk cache. Test: semantically similar pair scores above dissimilar pair (fails with the hash embedding).
3.2 `src/research/index.py`: FAISS flat index over corpus chunks; `search(query, k)`. Test: retrieves the known source chunk for a held-out probe.

## Phase 4: Systems (one class per system, common interface `answer(item) -> Prediction`)
`Prediction`: option/label, confidence, tokens (real, from Ollama counters), latency, rounds, route, evidence ids, raw output.
4.1 B0 LLM-only. 4.2 B1 vector RAG. 4.3 B2 medical RAG (query-expansion + relevance filter). 4.4 B3 hybrid vector+entity-graph, no routing. 4.5 B4 CRAG-style (evaluate retrieval, rewrite on low score). 4.6 B5 Adaptive-RAG-style (complexity classifier picks 0/1/multi-step). 4.7 B7 fixed multi-agent (planner, retriever, verifier, reasoner, always max rounds). 4.8 MedAgentX-ACMR (same agents, router decides stop/continue/abstain using C_total).
Each: unit test with a stub LLM that checks the control flow (rounds, stop conditions), plus a smoke run on 3 real items.
4.9 Ablations A–F via config flags on 4.8; test that each flag changes behavior.

## Phase 5: Metrics and statistics (`src/research/stats.py`)
accuracy, bootstrap 95% CI, McNemar exact test, ECE (15 bins), Brier, AUROC of confidence, risk-coverage / selective accuracy, token and latency summaries, Holm correction for multiple comparisons.
Tests use hand-computed small cases.

## Phase 6: Imaging
6.1 Load labelled CXR set; run TorchXRayVision; sensitivity, specificity, AUROC with Wilson CI per finding; rule-fallback reported separately. 6.2 Keep fail-closed stress tests but label them software verification.

## Phase 7: Runs
7.1 Pilot n=50 per benchmark, all systems; check for sanity (accuracy above chance, no crashes). 7.2 Scale to planned n with resumable JSONL per (benchmark, system, seed, item). 7.3 Ablations on MedQA subset. Runs go in background; progress logged.

## Phase 8: Paper
8.1 `scripts/research/make_tables.py` generates LaTeX tables and figures from JSONL. 8.2 Rewrite `main.tex` results, abstract, contributions to match data; add Limitations. 8.3 Remove unsupported claims and stale docs (readiness scores, "camera-ready", "0% built").

## Phase 9: Independent audit
Fresh subagent recomputes every number in `main.tex` from raw JSONL and the manifest; reports mismatches. I fix and re-run.

## Post-flight
- [ ] `pytest -q` all green (old 122 plus new)
- [ ] `python scripts/reproduce_all.py` regenerates results and tables
- [ ] Audit report has zero unexplained mismatches
- [ ] verification-before-completion run before any "done" claim
