# Research-Grade Evaluation and Publication Readiness: Design

Status: DRAFT, awaiting user approval. No code is written until approved.

## Goal

Turn MedAgentX from a working prototype into a publishable study. Every number in `paper/main.tex` must come from a script in this repo, run on public benchmarks, with all baselines and ablations, multiple seeds, confidence intervals and significance tests, using only free local compute (CPU, 15.7 GB RAM, no GPU, no Docker). An independent audit must be able to re-derive each reported number from raw per-item outputs.

Success means:
1. `python scripts/reproduce_all.py` regenerates all result files and all paper tables.
2. Accuracy is computed by real answer matching. The `is_correct = ... else 1` bug is gone and covered by a regression test.
3. The paper contains no number that lacks a result file behind it.
4. The paper states its limitations honestly, including the small local model and the sampled benchmark sizes.

## Non-goals

- Clinical validation, prospective studies or regulatory claims.
- Beating GPT-4-class models. The claim is relative: ACMR vs baselines on the same small model.
- Training or fine-tuning any model.
- UI, API or Docker deployment work.
- Reworking the agent architecture beyond the two known bugs.

## Decisions

### D1. Compute: free and local, CPU only (user choice B)
- Generator LLM: a 3B-class instruct model run with llama.cpp or Ollama (Qwen2.5-3B-Instruct, Q4 quantized). Fallback: `transformers` on CPU with a smaller model. The exact model, quantization and version are recorded in every result file.
- Embeddings: a small sentence-transformers model (BioLinkBERT is too slow to embed at scale on CPU; choose after a timing test).
- Vector store: Qdrant in local embedded mode (`QdrantClient(path=...)`). Knowledge graph: in-process NetworkX replacement for Neo4j, behind the existing `graph_store` interface. Docker is unavailable, and the paper must name this substitution.
- Rejected: hosted API (cost and key needed), hybrid (adds a second model family to explain).

### D2. Benchmarks (sampled, because of CPU speed)
| Benchmark | Role | Planned n | Source |
|---|---|---|---|
| MedQA (USMLE, 4-option) test | Primary text accuracy | 300 | Hugging Face |
| PubMedQA PQA-L | Evidence grounding | 300 | Hugging Face |
| MedMCQA dev | Coverage | 300 | Hugging Face |
| VQA-RAD test | Visual QA (closed yes/no) | all closed items in test | Already in `data/downloads` |
| CXR with pathology labels (CheXpert-small or NIH ChestX-ray14 subset, whichever is openly downloadable) | Imaging sensitivity and specificity | at least 40 positives per target finding | Hugging Face or Kaggle mirror |

Sample sizes are fixed by seed and recorded. If runtime allows, n grows. Retrieval corpus: guideline text plus PubMed abstracts and StatPearls-style open text for the covered topics. Corpus content and licence are listed in the paper. Test-set questions are never indexed (leakage check is a test).

### D3. Systems compared
B0 LLM-only, B1 vector RAG, B2 medical RAG, B3 hybrid graph-vector RAG without routing, B4 CRAG-style corrective RAG, B5 Adaptive-RAG-style router, B7 fixed multi-agent pipeline, and MedAgentX (ACMR). B6 (SEMA-RAG) is not reimplemented because there is no public code. The paper says so and compares conceptually. This removes B6 from the claimed baseline list, which currently overstates what exists.

Ablations A–F: remove each of S_rel gating, knowledge graph, contradiction penalty, fail-closed hard gate, early stopping, and verifier.

### D4. Metrics
- Accuracy with 95% bootstrap CI (10,000 resamples) and McNemar's test vs each baseline.
- Calibration: ECE (15 bins), Brier score, AUROC of confidence for correctness, selective-prediction accuracy at fixed coverage (risk-coverage curve).
- Grounding: citation support rate checked against retrieved text.
- Cost: real token counts (tiktoken-based), latency, retrieval rounds.
- Imaging: sensitivity, specificity, AUROC per finding with Wilson CIs, reported separately for the VLM and the rule fallback.
- Safety: fail-closed compliance reported as a software-verification result (stress cases), labelled as such, not as an empirical clinical result.
- Seeds: 3 seeds where the pipeline is stochastic; temperature 0 elsewhere.

### D5. Vision
No GPU means a large VLM is not feasible. Use TorchXRayVision (DenseNet, CPU-capable) as the primary perception model on the CXR benchmark, with the rule-based fallback reported separately. VQA-RAD is evaluated for closed-question answering with whatever VLM is feasible on CPU. If none is feasible, the paper reports the VQA-RAD result for the retrieval and reasoning stack only and says so.

### D6. Known defects fixed first, each with a failing test first
1. `is_correct` always 1.
2. `query_patient()` hardcoded `delta_c=0.0`.
3. Missing image path passes quality control.
4. Token counting via whitespace split.
5. Default VLM timeout of 180 s.

### D7. Team (fresh subagent per task, two-stage review)
Data engineer, metrics and baselines engineer, experiment runner, paper writer, independent auditor. The auditor does not see the writer's notes. It recomputes every table from raw per-item JSONL files and reports discrepancies. I read each diff and re-run tests myself before accepting any report.

### D8. Paper
Rewrite results sections from generated files. Remove "camera-ready", the 8.5/8.8 readiness scores that no experiment supports, and the 0% hallucination claim unless the grounding metric supports it. Reconcile docs that contradict each other (`PROJECT_AUDIT.md` says 0% built). Venue: choose after results exist. Realistic targets are a workshop, a conference such as IEEE BHI, or JBHI if results are strong.

## Risks

- A 3B model may score near chance on MedQA (expect roughly 40–50%). ACMR may then show small or no gain. The paper reports whatever the data shows. If ACMR does not beat baselines on accuracy, the contribution is cost, calibration and safety, and the framing follows the data.
- CPU runtime: a MedQA item with a multi-agent loop may take 30–120 s. Roughly 900 text items times 8 systems plus ablations is on the order of days. Mitigation: run in the background with resumable per-item caching, start with n=100 pilots, and scale n up only after the pilot passes.
- Downloaded datasets may need licence acceptance (CheXpert, MIMIC). Only openly downloadable data is used. If no labelled CXR set is reachable, the imaging claims are reduced to the VQA-RAD plus rule-based results and the paper says so.
- Local Ollama or llama.cpp installation on Windows may need admin rights.

## Open questions (need your answer)

1. Runtime budget: is a multi-day background run acceptable, or should n be capped for a roughly one-day total?
2. May I install Ollama (or llama.cpp) and download roughly 5–10 GB of models and datasets to this machine?
3. Is it acceptable to drop B6 (SEMA-RAG) as a reimplemented baseline and compare it conceptually?
4. Target venue, if you have one in mind. Otherwise I decide after the results.

## Out of scope (future specs)

- Fine-tuning, larger models on rented GPUs, clinician reader study, prospective validation.
- Neo4j and Qdrant server deployment benchmarks under load.
