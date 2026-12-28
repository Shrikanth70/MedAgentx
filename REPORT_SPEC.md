---
page_size: A4
margins: top 1in, bottom 1in, left 1.5in, right 1in
body_font: Times New Roman, 12pt, line spacing 1.5, justified
heading_fonts: H1 16pt bold caps centered, H2 14pt bold, H3 12pt bold
code_font: Courier New, 9pt
header: [project title]
footer: page number centered; roman numerals for front matter, arabic from Chapter 1
cover: [college name, department, project title, student names + roll numbers, guide, academic year]
figure_caption: below, "Fig. X.Y: ..."
table_caption: above, "Table X.Y: ..."
reference_style: IEEE
total_pages_target: [e.g. 60-80]
---

# REPORT SPECIFICATION

## Formatting and evidence policy

This specification maps the MedAgentX repository to the structure of the supplied
reference report. The reference uses a cover page, certificate, abstract, table of
contents, four numbered chapters, and references. Its chapter order is:

1. **INTRODUCTION**
2. **LITERATURE SURVEY**
3. **DESIGN OF THE PROPOSED SYSTEM / METHOD / ALGORITHM**
4. **CONCLUSION AND FUTURE SCOPE**
5. **REFERENCES**

The reference does not contain a separate declaration, acknowledgement, list of
figures, list of tables, abbreviations page, or appendix in the extracted text. This
specification adds those requested report components while preserving the reference's
chapter order. The reference uses formal academic third person, numbered subsections
(`1.1`, `1.2`, and nested `2.4.1` style), paragraph-based explanation, bullet lists for
objectives and terminology, tables with captions above, and figures with captions below.
Its citations are numeric IEEE-style bracket citations such as `[1]` and `[10]–[13]`.

All implementation statements below are based on repository files. A citation in the
form `(src/path/file.py)` identifies the implementation evidence. Claims about
clinical effectiveness, diagnostic accuracy, token savings, or prospective use are not
made unless a reproducible repository artifact establishes them.

# FRONT MATTER

## Cover page

**MedAgentX: Adaptive Confidence-Guided Multi-Agent Framework for Multimodal Clinical
Decision Support with Fail-Closed Safety Gating**

Project report submitted in partial fulfillment of the requirements for the award of
the degree of **[TODO: degree name]** in **[TODO: department/programme]**.

| Field | Value |
|---|---|
| College/institution | `[TODO: needs input from author]` |
| Department | `[TODO: needs input from author]` |
| Student 1 and roll number | Bhukya Srikanth — `[TODO: roll number]` |
| Student 2 and roll number | Banoth Elisharaj — `[TODO: roll number]` |
| Guide | G. Baby Lakshmi Prasanna — `[TODO: official designation confirmation]` |
| Academic year | `[TODO: needs input from author]` |

## Certificate

Use the reference report's certificate wording and signature layout. Replace the
bracketed fields with the approved institutional text, project title, student
identifiers, supervisor, coordinator, place, and date.

`[TODO: obtain signed certificate and institutional wording]`

## Declaration

`[TODO: insert institution-approved declaration of original work, student names,
identifiers, signatures, place, and date]`

## Acknowledgement

`[TODO: write acknowledgement naming the guide, department, institution, dataset and
open-source communities as appropriate]`

## Abstract

MedAgentX is a research-oriented clinical decision-support application that combines
clinical text, laboratory values, and medical-image observations with guideline
retrieval. Its reasoning tier is implemented as an Adaptive Confidence-Guided
Multi-Agent Retrieval (ACMR) workflow. A planner extracts entities and decomposes a
question, a hybrid retriever collects vector and graph evidence, a verifier checks
relevance and safety conditions, and a reasoner produces the final report
(src/agents/planner.py; src/agents/retriever.py; src/agents/verifier.py;
src/agents/reasoner.py). The multimodal tier defines validated contracts for visual
findings, quality, status, and document extraction (src/multimodal/contracts.py).
Image ingestion performs quality checks and attempts to remove configured DICOM
identifiers before inference (src/multimodal/ingestion.py). The vision engine can call
an Ollama-backed Qwen-VL model, retry transient failures, and use a secondary model
without manufacturing normal findings on failure (src/multimodal/vision_engine.py).

The ACMR router uses confidence thresholds, evidence relevance, contradiction
classification, and imaging status to stop, retrieve again, request better input,
escalate to a human, or abstain (src/orchestrator/router.py). The confidence
calculation combines vector evidence, graph evidence, verifier agreement,
completeness, novelty, contradiction penalty, visual uncertainty, and evidence count
(src/orchestrator/confidence.py). The repository provides Streamlit and FastAPI
interfaces and Docker Compose definitions for Qdrant, Neo4j, PostgreSQL, and Redis
(app.py; src/api/app.py; docker-compose.yml).

`[TODO: add measured study population, experimental protocol, results, limitations,
and validated clinical claims. The current repository does not by itself establish
clinical efficacy or safety in clinical practice.]`

**Keywords:** clinical decision support, multimodal AI, retrieval-augmented
generation, multi-agent system, medical imaging, fail-closed safety, evidence
relevance, confidence-guided routing.

## Table of contents

Generate automatically after pagination. The order shall be:

1. Introduction
2. Literature Survey
3. Design of the Proposed System / Method / Algorithm
4. Conclusion and Future Scope
5. References
6. Appendix

## List of Figures

See the numbered list at the end of this specification. Include all Mermaid diagrams
and screenshot placeholders in the final typeset report.

## List of Tables

See the numbered list at the end of this specification.

## Abbreviations

| Abbreviation | Meaning |
|---|---|
| ACMR | Adaptive Confidence-Guided Multi-Agent Retrieval |
| API | Application Programming Interface |
| CDSS | Clinical Decision Support System |
| DICOM | Digital Imaging and Communications in Medicine |
| ECG | Electrocardiogram |
| EHR | Electronic Health Record |
| LLM | Large Language Model |
| MRI | Magnetic Resonance Imaging |
| NIfTI | Neuroimaging Informatics Technology Initiative format |
| PHI | Protected Health Information |
| QC | Quality Control |
| RAG | Retrieval-Augmented Generation |
| VLM | Vision-Language Model |
| WBC | White Blood Cell count |

# CHAPTER 1 — INTRODUCTION

## 1.1 Problem Definition, Significance and Objectives

### Problem definition

Clinical decision support must combine heterogeneous information rather than treating
a clinical question as an isolated text prompt. In this repository, a patient case can
contain demographics, vital signs, laboratory biomarkers, history, allergies,
medications, and a clinical question (src/orchestrator/patient.py). A multimodal case
can additionally contain imaging analysis and uploaded document text
(src/multimodal/contracts.py).

The engineering problem addressed by MedAgentX is the construction of an evidence-
grounded workflow that can parse this information, retrieve guideline evidence,
identify relevance and safety conflicts, and return a structured decision-support
response. The system is explicitly designed not to convert an unavailable or failed
image inference into an unsupported normal interpretation
(src/multimodal/vision_engine.py; src/orchestrator/router.py).

### Significance

The repository identifies four operational concerns: cross-disease evidence mismatch,
incomplete imaging perception, clinical contraindication handling, and unnecessary
retrieval iterations. These concerns are addressed in code by the relevance score
`s_rel`, explicit contradiction classes, imaging hard gates, and adaptive routing
(src/agents/verifier.py; src/orchestrator/router.py). The application is positioned as
clinician augmentation; the Streamlit interface displays a clinical disclaimer and
the README states that physician judgement is not replaced (app.py; README.md).

### Objectives

1. Represent patient and multimodal observations with typed Pydantic contracts
   (src/orchestrator/patient.py; src/multimodal/contracts.py).
2. Extract structured information from clinical vignettes and laboratory reports
   (src/orchestrator/patient.py; src/multimodal/document_parser.py).
3. Apply image quality checks and configured DICOM metadata removal before visual
   inference (src/multimodal/ingestion.py).
4. Support a pluggable primary and secondary vision model with retries and explicit
   failure statuses (src/multimodal/vision_engine.py).
5. Retrieve guideline chunks and graph triples and preserve evidence provenance
   (src/knowledge/hybrid_retriever.py; src/agents/retriever.py).
6. Verify evidence relevance, agreement, completeness, novelty, contradictions, and
   safety severity (src/agents/verifier.py).
7. Route the workflow using composite confidence and fail-closed safety rules
   (src/orchestrator/confidence.py; src/orchestrator/router.py).
8. Expose consultation through a Streamlit dashboard and versioned FastAPI endpoints
   (app.py; src/api/routes.py).
9. Provide automated regression coverage for agents, retrieval, ingestion,
   orchestration, evaluation, and vision behavior (tests/).

## 1.2 Methodologies

The implementation follows a two-tier method. The perception tier parses documents,
validates medical images, and generates structured `VisionResult` objects. The
reasoning tier executes planner, retriever, verifier, and reasoner components inside
an adaptive loop (src/multimodal/ingestion.py; src/multimodal/vision_engine.py;
src/orchestrator/system.py).

The ACMR loop starts with planning, retrieves evidence, verifies it, calculates
confidence, and asks the router whether to stop, re-retrieve, resolve a contradiction,
abstain, request more input, or escalate. Query adaptation uses missing evidence and
retrieval gaps (src/orchestrator/system.py; src/agents/planner.py).

## 1.3 Outline of the Results

The repository contains pytest tests and evaluation scripts, but the report must
separate test outcomes from clinical performance. The README badge states 122 passing
tests, while the authoritative result should be regenerated with the project test
command before submission (README.md; tests/).

`[TODO: report the exact command, environment, commit, test count, runtime, and any
measured evaluation results. Do not copy README badges as clinical evidence.]`

## 1.4 Scope of the Project

The implemented scope includes:

- clinical vignette parsing and structured patient state;
- regular-expression extraction of selected vital signs and biomarkers;
- text and report parsing for laboratory values;
- image quality assessment, DICOM-style metadata sanitization, and image preprocessing;
- Ollama-compatible VLM inference and deterministic fallback components;
- hybrid local guideline matching with vector and graph evidence representations;
- adaptive multi-agent consultation and safety-aware routing;
- Streamlit dashboard, FastAPI service, Docker Compose infrastructure, scripts, and tests.

The code does not demonstrate a deployed hospital integration, prospective validation,
formal regulatory approval, or a clinical database schema owned by the application.
Although PostgreSQL and Redis are declared in Docker Compose and settings, the core
retrieval path loads `data/processed/chunks.json` and constructs graph evidence from
retrieved chunks (docker-compose.yml; config/settings.py;
src/knowledge/hybrid_retriever.py).

## 1.5 Organization of the Report

Chapter 2 defines terminology, surveys implementation-relevant methods, and records
the software stack. Chapter 3 presents the architecture, data flow, modules,
contracts, algorithms, interfaces, and test method. Chapter 4 states conclusions,
limitations, and realistic future scope. References are listed in IEEE order and the
appendix records the file tree and selected code listings.

# CHAPTER 2 — LITERATURE SURVEY

## 2.1 Introduction to the Problem Domain Terminology

**Clinical decision support system:** the repository's software that returns an
evidence-backed consultation, confidence, trace, and safety metadata through the
orchestrator and API (src/api/routes.py; src/orchestrator/system.py).

**Retrieval-augmented generation:** a workflow in which retrieved guideline evidence
is supplied to downstream reasoning. MedAgentX represents evidence as vector chunks
and graph triples and passes verified evidence to the reasoner
(src/knowledge/hybrid_retriever.py; src/agents/retriever.py).

**Vision finding:** a validated label, ontology code, location, probability,
uncertainty, criticality flag, and spatial evidence bundle
(src/multimodal/contracts.py).

**Fail-closed routing:** a safety policy in which failed, timed-out, unsupported, or
low-quality imaging does not become an automated normal conclusion; the router
returns an input request or abstention (src/orchestrator/router.py).

**Composite evidence confidence:** a bounded score assembled from vector, graph,
agreement, completeness, novelty, contradiction, visual status, uncertainty, and
evidence-count terms (src/orchestrator/confidence.py).

**Relevance gate (`S_rel`):** the verifier's fraction of retrieved chunks matching
detected disease intent or supported content terms (src/agents/verifier.py).

## 2.2 Existing Solutions and Design Alternatives

The repository contains explicit baseline classes used for comparison of software
behaviour: `B0LLMOnly`, `B1VectorRAG`, `B2MedicalRAG`, and
`B7FixedMultiAgent` (src/baselines/b0_llm_only.py; src/baselines/b1_vector_rag.py;
src/baselines/b2_medical_rag.py; src/baselines/b7_fixed_multiagent.py).

The implemented alternative families are:

1. direct LLM-only response;
2. vector retrieval;
3. medical retrieval;
4. fixed multi-agent execution;
5. adaptive ACMR execution with verifier and router controls.

`[TODO: add peer-reviewed comparison studies and measured baseline results from a
reproducible experiment. The baseline classes alone are not a performance result.]`

## 2.3 Related Works

The repository includes an IEEE manuscript and bibliography that can supply the
project's related-work discussion (paper/main.tex; paper/references.bib). The final
student report should discuss only works actually cited and should verify bibliographic
metadata against the cited source.

Suggested themes, grounded in the implementation, are hybrid retrieval, medical
vision-language inference, confidence calibration, structured clinical extraction,
multi-agent orchestration, and safety-aware abstention.

`[TODO: verify every paper, publication year, DOI/URL, and the final inclusion order.]`

## 2.4 Tools and Technologies Used

### 2.4.1 Programming and application stack

Python is the implementation language. FastAPI and Uvicorn provide the service layer;
Streamlit provides the interactive dashboard; Pydantic and pydantic-settings define
contracts and environment configuration; Structlog provides structured logging
(requirements.txt; src/api/app.py; app.py; config/settings.py; config/logging.py).

### 2.4.2 Retrieval, model, and infrastructure stack

The declared dependencies include LangChain, LangChain Community, LangGraph,
Qdrant Client, Neo4j, psycopg2-binary, Redis, HTTPX, AnyIO, pytest, pytest-asyncio,
and python-dotenv (requirements.txt). The configuration names Ollama for the LLM and
Qdrant, Neo4j, PostgreSQL, and Redis services (config/settings.py). Docker Compose
declares Qdrant `v1.8.0`, Neo4j `5.17.0-community`, PostgreSQL `16-alpine`, and
Redis `7-alpine` (docker-compose.yml).

### 2.4.3 Data and knowledge sources

The repository contains raw guidelines, processed chunks, graph triples, vector cache,
sample images, and VQA-RAD parquet files. Scripts build or inspect embeddings,
graphs, multimodal datasets, and ingestion outputs (data/; scripts/). The report
must identify the provenance, license, split, and de-identification status of every
dataset used in an experiment.

`[TODO: document exact dataset versions, licenses, record counts, preprocessing
parameters, and data governance approvals.]`

# CHAPTER 3 — DESIGN OF THE PROPOSED SYSTEM / METHOD / ALGORITHM

## 3.1 Block Diagram

**Fig. 3.1: MedAgentX two-tier multimodal clinical decision-support architecture**

```mermaid
flowchart TD
    I[Clinical vignette, labs, report, image] --> P[Input parsing]
    P --> C[PatientCase and document fields]
    I --> Q[MedicalImageIngestion quality gate]
    Q -->|acceptable| V[PluggableVisionEngine]
    Q -->|rejected| A[Request more input]
    V --> R[VisionResult]
    V -->|failed or timed out| F[Fail-closed status]
    C --> O[ACMR Orchestrator]
    R --> O
    O --> PL[Agent 1 Planner]
    PL --> RE[Agent 2 Hybrid Retriever]
    RE --> VE[Agent 3 Verifier]
    VE --> CC[Composite confidence]
    CC --> RT[ACMR Router]
    RT -->|retrieve or resolve| RE
    RT -->|stop| RS[Agent 4 Reasoner]
    RT -->|abstain/request/escalate| S[Safety response]
    RS --> OUT[Structured CDSS report with evidence and trace]
```

The image and document branches converge only after typed observations are produced.
The reasoning loop is stateful and records iteration, scores, evidence, route decision,
status, report, citations, token count, and trace
(src/orchestrator/state.py; src/orchestrator/system.py).

## 3.2 Module Description

### 3.2.1 Application interfaces

The Streamlit entry point configures the page, exposes clinical-vignette and
multimodal tabs, shows ACMR parameters, and renders consultation results
(app.py). The FastAPI entry point registers health, consultation, patient-consult,
and multimodal-consult routes and serves the static dashboard
(src/api/app.py; src/api/routes.py).

| Table 3.1: Public service endpoints | Request purpose | Main response fields |
|---|---|---|
| `GET /health` | Basic application probe | status, app, env |
| `GET /api/v1/health` | Qdrant and Neo4j health probe | service health |
| `POST /api/v1/consult` | Text consultation | answer, evidence, confidence, trace |
| `POST /api/v1/patient-consult` | Parsed or structured patient case | report, safety, route, citations |
| `POST /api/v1/multimodal-consult` | Text, report, and image reference | imaging, labs, report, safety |

### 3.2.2 Patient and document processing

`PatientVignetteParser.parse` extracts age, sex, blood pressure, heart rate,
respiratory rate, oxygen saturation, temperature, selected laboratory values,
allergies, history, and a clinical question. `PatientCase` derives hypotension,
hypoxemia, severe renal impairment, hyperkalemia, and septic-shock flags
(src/orchestrator/patient.py). `ClinicalDocumentParser.parse_report` extracts named
biomarkers and blood-gas fields with regular expressions
(src/multimodal/document_parser.py).

### 3.2.3 Image ingestion and perception

`MedicalImageIngestion.validate_image_quality` accepts a path, bytes, or PIL image,
checks minimum resolution, exposure/contrast, and Laplacian edge variance, and
returns a `QualityAssessment` (src/multimodal/ingestion.py). The same module attempts
to read DICOM through pydicom when available, removes configured PHI keywords, and
preserves selected acquisition metadata. `QwenVLMModel` sends a JSON-constrained
image prompt to Ollama; `PluggableVisionEngine` coordinates retry, fallback, and
failure status (src/multimodal/vision_engine.py).

### 3.2.4 Agents and knowledge layer

| Table 3.2: ACMR module responsibilities | Evidence |
|---|---|
| Planner and reformulator | Decomposes questions, extracts entities, adapts queries |
| Hybrid retriever | Generates finding queries, deduplicates chunks/triples, enriches provenance |
| Verifier and critic | Scores relevance/agreement/completeness and classifies safety |
| Reasoner | Produces a structured clinical or radiology report |
| Confidence calculator | Computes bounded `C_total` |
| Router | Selects the next explainable, safety-aware action |

Evidence: (src/agents/planner.py; src/agents/retriever.py; src/agents/verifier.py;
src/agents/reasoner.py; src/orchestrator/confidence.py; src/orchestrator/router.py).

### 3.2.5 Data stores and preprocessing scripts

`HybridRetriever` loads processed chunks from `data/processed/chunks.json`, scores
query tokens and clinical phrases, and emits vector evidence plus derived graph
triples (src/knowledge/hybrid_retriever.py). `VectorStoreClient` wraps Qdrant and
`GraphStoreClient` wraps Neo4j health and Cypher operations
(src/knowledge/vector_store.py; src/knowledge/graph_store.py). Scripts ingest
guidelines, build embeddings and graphs, construct the multimodal dataset, run demos,
and execute evaluations (scripts/).

## 3.3 Theoretical Foundation / Algorithms

### 3.3.1 Patient and document extraction

Extraction is deterministic pattern matching. For example, the report parser iterates
over biomarker patterns and stores the first successfully converted numeric match:

**Listing 3.1: Laboratory field extraction (abridged)**

```python
for biomarker, regex_list in patterns.items():
    for pat in regex_list:
        match = re.search(pat, text, re.IGNORECASE)
        if match:
            val_str = match.group(1).replace(">", "").replace("<", "").strip()
            try:
                extracted[biomarker] = float(val_str)
                break
            except ValueError:
                continue
```

(src/multimodal/document_parser.py)

### 3.3.2 Hybrid evidence retrieval

The retriever tokenizes the query, applies topic/category/content and selected
phrase scores, retains chunks above a relative cutoff, and maps each retained chunk
to a `MANAGED_BY` graph triple. Agent-level retrieval executes multiple finding queries,
deduplicates evidence, and enriches source, year, guideline body, section, and URL
fields (src/knowledge/hybrid_retriever.py; src/agents/retriever.py).

### 3.3.3 Evidence verification and safety classification

The verifier derives `S_rel` by matching query disease intent against evidence
category, content, and topic. It also labels insufficient evidence, evidence conflict,
clinical contraindication, drug interaction, allergy contraindication, and unresolved
uncertainty where its rule set detects the corresponding patterns
(src/agents/verifier.py). This is a rule-based implementation, not evidence that the
rules are clinically complete.

### 3.3.4 Composite confidence objective

For ordinary cases, the implemented score is:

`C_total = clamp(0.30(S_vec S_rel) + 0.20(S_graph S_rel) + 0.20V_agree`

`                 + 0.20 completeness + 0.10 novelty - 0.15R_contra - Pi, 0, 1)`

When the contradiction type is `CLINICAL_CONTRAINDICATION`, the contradiction term is
not subtracted because the evidence supports a safety constraint. The penalty `Pi`
adds `0.25` for non-OK vision status, `0.15` times clamped visual uncertainty, and
`0.10` when fewer than two evidence items are present
(src/orchestrator/confidence.py).

### 3.3.5 Adaptive routing algorithm

**Listing 3.2: Fail-closed imaging gate (abridged)**

```python
if requires_imaging and v_status_str and v_status_str != "OK":
    if v_status_str == "LOW_QUALITY":
        return RouterDecision(
            action=ACMRAction.REQUEST_MORE_INPUT.value,
            reason=f"Image quality inadequate: {reasons_str}. New acquisition required.",
        )
    return RouterDecision(
        action=ACMRAction.ABSTAIN_INSUFFICIENT_EVIDENCE.value,
        reason=f"Imaging perception incomplete (status={v_status_str}). "
               "Automated normal conclusion forbidden.",
    )
```

(src/orchestrator/router.py)

After hard gates, the router handles critical pathology escalation, contraindication
constraints, evidence conflicts, insufficient evidence, low relevance, low confidence,
high-confidence stopping, saturation, loop detection, and maximum iterations
(src/orchestrator/router.py).

### 3.3.6 End-to-end execution sequence

**Fig. 3.2: Text consultation sequence**

```mermaid
sequenceDiagram
    participant U as User/API
    participant S as MedAgentXSystem
    participant P as Planner
    participant R as Retriever
    participant V as Verifier
    participant C as Confidence
    participant X as Router
    participant N as Reasoner
    U->>S: query(user_query)
    S->>P: plan(query)
    loop Until stop, abstain, or max iteration
        S->>R: retrieve_evidence(query, entities)
        R-->>S: vector and graph evidence
        S->>V: verify(query, evidence)
        V-->>S: scores, gaps, safety classification
        S->>C: calculate composite confidence
        C-->>S: C_total
        S->>X: route_explainable(state)
        X-->>S: action and reason
    end
    S->>N: reason(verified evidence and patient context)
    N-->>S: report and citations
    S-->>U: SystemResponse
```

### 3.3.7 Data model and relationships

**Fig. 3.3: Conceptual entity relationship diagram**

```mermaid
erDiagram
    PATIENT_CASE ||--o| IMAGING_ANALYSIS : contains
    PATIENT_CASE ||--o{ ALLERGY : records
    PATIENT_CASE ||--o{ MEDICATION : records
    PATIENT_CASE ||--o{ LAB_VALUE : contains
    IMAGING_ANALYSIS ||--o{ VISUAL_FINDING : yields
    VISUAL_FINDING ||--o| VISUAL_EVIDENCE : supported_by
    VISION_RESULT ||--o| QUALITY_ASSESSMENT : has
    VISION_RESULT ||--o{ VISUAL_FINDING : contains
    ACMR_STATE ||--o{ EVIDENCE_CHUNK : collects
    ACMR_STATE ||--o{ GRAPH_TRIPLE : collects
    ACMR_STATE ||--o| ROUTER_DECISION : produces
    ACMR_STATE ||--o| REPORT : produces
```

The diagram is conceptual: the core entities are Pydantic objects and dictionaries,
not relational tables created by the application
(src/orchestrator/patient.py; src/multimodal/contracts.py;
src/orchestrator/state.py; src/orchestrator/router.py).

## 3.4 Configuration, setup, and execution

The settings object reads `.env` and provides defaults for model, service URLs,
retrieval limits, confidence thresholds, seed, and temperature
(config/settings.py). The declared dependency installation source is
`requirements.txt`. The main execution surfaces are:

```text
streamlit run app.py
uvicorn src.api.app:app --reload
docker compose up -d
pytest
```

`[TODO: verify these commands in a clean environment and document Python version,
Ollama model pull, guideline ingestion order, embedding/graph build order, service
readiness, and Windows-specific instructions.]`

## 3.5 Testing and evaluation methodology

The test directory covers ACMR orchestration, agents, baselines, data pipeline,
evaluation, hybrid retrieval, imaging analysis, patient engine, radiology reasoning,
retriever grounding, router safety, system integration, verifier refactoring,
multimodal contracts, and vision behavior (tests/). Vision tests specifically exercise
successful inference, timeout behavior, retry backoff, secondary fallback, and the
zero-placeholder guarantee (tests/test_vision_engine.py). Evaluation scripts include
vision CDSS evaluation and reproducibility orchestration
(scripts/eval_vision_cdss.py; scripts/reproduce_all.py).

`[TODO: record test command, Python and dependency versions, coverage, fixture
limitations, dataset split, random seeds, metrics, confidence intervals, and
independent clinical review protocol.]`

## 3.6 Screenshots and user interface

Insert the following screenshots after capturing them from a running local instance:

![Figure 3.4: MedAgentX Streamlit clinical vignette consultation view](screenshots/streamlit_clinical_vignette.png)

![Figure 3.5: MedAgentX multimodal scan and laboratory intake view](screenshots/streamlit_multimodal_intake.png)

![Figure 3.6: FastAPI interactive documentation and health response](screenshots/fastapi_docs_health.png)

![Figure 3.7: Safety alert, abstention, and evidence trace output](screenshots/safety_gate_output.png)

# CHAPTER 4 — CONCLUSION AND FUTURE SCOPE

## 4.1 Conclusion

The repository implements a modular multimodal CDSS prototype. Typed patient,
document, and vision contracts connect input processing to an adaptive reasoning loop.
The loop combines planning, hybrid evidence retrieval, rule-based verification,
confidence computation, and explainable routing. Image quality and inference failure
are represented explicitly, and router branches prevent failed imaging from being
silently treated as normal. FastAPI and Streamlit provide two user-facing surfaces,
while tests cover core orchestration and failure modes.

This conclusion describes implemented mechanisms, not clinical validation. The
repository does not establish that the generated recommendations are safe or accurate
for patient care.

## 4.2 Limitations

1. Several clinical classifications and relevance checks are keyword/rule based
   (src/agents/verifier.py; src/knowledge/hybrid_retriever.py).
2. `HybridRetriever` loads a local JSON chunk file and derives simple graph triples;
   the full Qdrant/Neo4j clients are separate wrappers and are not the only retrieval
   path (src/knowledge/hybrid_retriever.py; src/knowledge/vector_store.py;
   src/knowledge/graph_store.py).
3. The VLM requires a reachable Ollama endpoint and a compatible model; fallback
   behavior is status-oriented rather than a substitute for clinical interpretation
   (src/multimodal/vision_engine.py; config/settings.py).
4. Configured defaults include development credentials and a mock OpenAI key; secrets
   must be supplied through deployment configuration rather than committed defaults
   (config/settings.py; .env.example).
5. The configured DICOM tag list is a project-level filter, not evidence of complete
   de-identification compliance (src/multimodal/ingestion.py).
6. No source file demonstrates prospective clinical deployment, regulatory clearance,
   or human-subjects approval.
7. Test fixtures and scripts may use mocks and synthetic/sample data; these cannot be
   interpreted as clinical performance (tests/; scripts/).
8. The repository contains broad infrastructure declarations, but application-level
   persistence and authentication are not demonstrated in the reviewed service routes
   (docker-compose.yml; src/api/routes.py).

## 4.3 Future Scope

The following extensions are directly implied by the current interfaces:

- replace keyword retrieval with production-tested semantic vector and graph
  traversal while retaining provenance and relevance gates;
- add authenticated, audited persistence for cases, reports, and trace records;
- expand DICOM/NIfTI handling, modality validation, calibration, and quality metrics;
- evaluate multiple VLMs and calibrated uncertainty estimators on disclosed datasets;
- add clinician review workflows, override capture, and prospective usability studies;
- formalize dataset governance, PHI testing, threat modeling, and regulatory controls;
- add multilingual and structured EHR adapters;
- benchmark latency, token usage, retrieval quality, abstention precision, and
  safety sensitivity using reproducible protocols.

`[TODO: prioritize future work with the authors' resource, regulatory, and clinical
requirements.]`

# REFERENCES

Use IEEE numbering in order of first citation. The following references are real
software, standards, or repository-declared technologies used by the implementation;
verify versions and URLs at submission time.

[1] Python Software Foundation, “Python 3 Documentation,” [Online]. Available:
https://docs.python.org/3/

[2] S. Choudhary et al., “Pydantic documentation,” [Online]. Available:
https://docs.pydantic.dev/

[3] FastAPI, “FastAPI documentation,” [Online]. Available:
https://fastapi.tiangolo.com/

[4] Streamlit, “Streamlit documentation,” [Online]. Available:
https://docs.streamlit.io/

[5] Qdrant, “Qdrant documentation,” [Online]. Available:
https://qdrant.tech/documentation/

[6] Neo4j, “Neo4j Python Driver Manual,” [Online]. Available:
https://neo4j.com/docs/python-manual/current/

[7] Ollama, “Ollama API documentation,” [Online]. Available:
https://github.com/ollama/ollama/blob/main/docs/api.md

[8] pytest Development Team, “pytest documentation,” [Online]. Available:
https://docs.pytest.org/

[9] Docker, “Docker Compose documentation,” [Online]. Available:
https://docs.docker.com/compose/

[10] National Electrical Manufacturers Association, “DICOM Standard,” [Online].
Available: https://www.dicomstandard.org/current/

[11] structlog contributors, “structlog documentation,” [Online]. Available:
https://www.structlog.org/

Additional peer-reviewed medical-AI references shall be taken from the verified
bibliography used by the project manuscript (paper/references.bib).

`[TODO: complete IEEE metadata for every manuscript citation and remove any reference
not cited in the final report.]`

# APPENDIX

## Appendix A — Repository file tree

The final report should include the complete tree, excluding `.git`, caches, virtual
environments, and binary/generated files when they obscure the source structure:

```text
MedAgentX/
├── app.py
├── config/
│   ├── logging.py
│   └── settings.py
├── data/
│   ├── datasets/medical_imaging/
│   ├── downloads/
│   ├── embeddings/
│   ├── processed/
│   ├── raw/guidelines/
│   └── samples/
├── scripts/
├── src/
│   ├── agents/
│   ├── api/
│   ├── baselines/
│   ├── evaluation/
│   ├── knowledge/
│   ├── multimodal/
│   └── orchestrator/
├── tests/
├── ui/
├── docker-compose.yml
├── requirements.txt
├── README.md
└── paper/
```

`[TODO: regenerate this tree with exact filenames and include the complete `ui/`,
`research/`, `docs/`, and `paper/` subtrees if required by the institution.]`

## Appendix B — Key code listings

Include the following short listings in the final report, each with a caption and
source citation:

1. Laboratory extraction loop — Listing 3.1 (src/multimodal/document_parser.py).
2. Composite confidence equation and penalty logic (src/orchestrator/confidence.py).
3. Fail-closed imaging gate — Listing 3.2 (src/orchestrator/router.py).
4. FastAPI multimodal request contract and response fields (src/api/routes.py).
5. Vision result and visual finding contracts (src/multimodal/contracts.py).

Keep each listing at approximately 20 lines or fewer and omit unrelated imports.

## Appendix C — Configuration and reproducibility checklist

- [ ] Python version and operating system recorded.
- [ ] Dependency lock or exact installed versions archived.
- [ ] `.env` values documented without secrets.
- [ ] Ollama model name and model checksum recorded.
- [ ] Qdrant and Neo4j readiness verified.
- [ ] Guideline source files and preprocessing hashes recorded.
- [ ] Dataset licenses, splits, and counts recorded.
- [ ] Random seeds and evaluation commands recorded.
- [ ] Test and coverage reports archived.
- [ ] Human review and governance approvals recorded.

# OPEN ITEMS

- [ ] Fill the cover, certificate, declaration, acknowledgement, institution, degree,
  student roll numbers, guide details, and academic year.
- [ ] Capture and insert the four requested interface/safety screenshots.
- [ ] Run the complete test suite in a clean environment and record exact results.
- [ ] Supply reproducible evaluation metrics; do not infer them from badges,
  manuscript claims, or placeholder fixtures.
- [ ] Verify dataset provenance, license, de-identification, and approvals.
- [ ] Validate the listed dependency versions and service images.
- [ ] Explain the production relationship between local JSON retrieval and Qdrant/
  Neo4j services.
- [ ] Review security of defaults, API authentication, PHI handling, logging, and
  arbitrary Cypher execution before deployment.
- [ ] Replace or qualify any clinical recommendation language through clinician
  review and regulatory assessment.
- [ ] Complete IEEE references from `paper/references.bib` and ensure every citation
  is used.
- [ ] Set the final page target after figures, tables, code listings, and front matter
  are typeset.

## Figure register

| Figure | Caption | Suggested asset |
|---|---|---|
| Fig. 3.1 | MedAgentX two-tier multimodal clinical decision-support architecture | Mermaid |
| Fig. 3.2 | Text consultation sequence | Mermaid |
| Fig. 3.3 | Conceptual entity relationship diagram | Mermaid |
| Fig. 3.4 | Streamlit clinical vignette consultation view | `screenshots/streamlit_clinical_vignette.png` |
| Fig. 3.5 | Streamlit multimodal scan and laboratory intake view | `screenshots/streamlit_multimodal_intake.png` |
| Fig. 3.6 | FastAPI interactive documentation and health response | `screenshots/fastapi_docs_health.png` |
| Fig. 3.7 | Safety alert, abstention, and evidence trace output | `screenshots/safety_gate_output.png` |

## Table register

| Table | Caption |
|---|---|
| Table 3.1 | Public service endpoints |
| Table 3.2 | ACMR module responsibilities |
