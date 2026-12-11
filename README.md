# ShieldBot — Insurance Conversational AI Assistant

> A document-grounded conversational assistant for customer insurance enquiries, built around the knowledge domain of **Ceylon Shield Insurance PLC**, a fictional insurer.

**Documentation date:** 10 December 2026

**Release designation:** **Release Candidate — Local Validation**  
**Production approval:** **Not granted**

---

## Release and sign-off statement

| Sign-off area | Current position |
|---|---|
| Core application implementation | R1–R11 implemented/integrated in the project |
| Staged Python compile check | Passed under Python 3.13.5 |
| Full Windows/Python 3.11 regression suite | Pending |
| Post-remediation R10 benchmark | Pending |
| Post-remediation manual chat acceptance | Pending |
| Real-insurer security, privacy, compliance and business approval | Not performed; required before any real deployment |
| Production release approval | **Not granted** |

**Release rule:** do not describe ShieldBot as production-ready, deploy it for real customers, or claim post-remediation benchmark performance until the outstanding local release gates have passed and the relevant business, security, privacy and compliance owners have approved the deployment.

## 1. Project overview

ShieldBot is a Retrieval-Augmented Generation (RAG) application that answers customer enquiries using a curated insurance knowledge base. It brings together document-aware ingestion, metadata and policy-version controls, semantic and keyword retrieval, Reciprocal Rank Fusion (RRF), CrossEncoder reranking, contextual query rewriting, bounded session memory, evidence-grounded answer generation, source citations, citation validation, a second-pass grounding check, deterministic guardrails and a Gradio customer interface.

The application is designed to make approved policy and service information easier to discover through natural conversation. It is not an insurance underwriter, claims adjudication system, policy administration platform, or substitute for a qualified adviser. The insurer and policy material used in this project are fictional. ShieldBot is not an official service of any real insurer and must not be used with real customer, policyholder or claims information.

### Project objectives

- Provide clear answers to insurance questions using approved, current, customer-facing source material.
- Preserve document provenance, version, product, status and audience metadata through ingestion and retrieval.
- Prevent internal-only and superseded material from being exposed in Customer mode.
- Support multi-document answers where a procedure or benefit depends on more than one source section.
- Make answers traceable through document and section citations, with an additional grounding-verification step.
- Handle normal conversation, contextual follow-ups, out-of-scope requests, advice boundaries, complaints and human-support routes consistently.
- Provide a local Gradio interface and a reproducible evaluation and regression-testing workflow.

## 2. Main capabilities

- **Smart document ingestion:** recursively reads Markdown knowledge-base documents and parses YAML front matter, retaining document identifiers, product, document type, version, effective date, status and audience metadata.
- **Structure-aware chunking:** splits documents using Markdown heading and section structure; preserves complete Markdown tables with their section context.
- **Version and audience controls:** retains source metadata and excludes superseded documents and `audience: internal` content from default Customer-mode evidence retrieval.
- **Semantic and keyword retrieval:** retrieves relevant passages using dense embeddings and BM25 keyword search, then fuses rankings using RRF.
- **Candidate reranking:** applies a CrossEncoder to reorder candidate passages before evidence selection. Its scores are ranking signals, not calibrated confidence probabilities.
- **Conversational query handling:** routes greetings, identity questions and other lightweight social turns without unnecessary retrieval; recognises complete standalone questions and rewrites contextual follow-ups when conversation history is needed.
- **Session-scoped memory:** maintains bounded conversational context for the current session. Conversation history is not intended to be shared between sessions.
- **Evidence-grounded responses:** generates answers from retrieved, validated evidence and provides document/section citations.
- **Citation and grounding checks:** validates citation identifiers and performs a second model-based grounding-verification pass. Verification is an additional safeguard, not a guarantee that every answer is correct.
- **Customer-safety guardrails:** distinguishes unrelated topics from genuine but unsupported insurance questions; prevents internal-source disclosure; declines personal financial recommendations; and preserves appropriate support or escalation routes for complaints and complex cases.
- **Gradio interface:** presents the customer chat experience, answer sources and feedback controls.
- **Operational safeguards:** uses local-first access defaults, environment-based credentials, LLM endpoint restrictions, feedback-log redaction and rotation, and authentication requirements for non-loopback access.

## 3. Solution architecture

```mermaid
flowchart TD
    A[Markdown knowledge base and YAML metadata] --> B[Ingestion and metadata validation]
    B --> C[Section-aware chunking and table preservation]
    C --> D[Embedding generation and ChromaDB]
    C --> E[BM25 keyword index]
    D --> F[Hybrid retrieval and RRF]
    E --> F
    F --> G[CrossEncoder reranking]
    G --> H[Customer evidence and metadata validation]
    H --> I[Grounded answer generation and citations]
    I --> J[Citation validation]
    J --> K[Grounding verification]
    K --> L[Gradio customer interface]
    M[Intent routing and deterministic guardrails] --> N[Request orchestration]
    O[Session memory and query rewriting] --> N
    N --> F
    M --> N
```

Conversation-intent routing, deterministic guardrails, query rewriting and bounded session memory operate in the request-orchestration path. Customer-mode metadata filtering is enforced before evidence is made available to answer generation. The answer service can use supplementary retrieval for questions that require multiple source sections; it must still have the required active, public evidence before returning the corresponding procedural answer.

### Retrieval and model components

| Component | Current implementation |
|---|---|
| Runtime target | Python 3.11 |
| Environment management | `uv` |
| Dense embedding model | `BAAI/bge-small-en-v1.5` — 384 dimensions |
| Vector database | ChromaDB with local persistence |
| Keyword retrieval | BM25 using `rank-bm25` |
| Rank fusion | Reciprocal Rank Fusion; configured constant `k = 60` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Language-model access | Configurable OpenAI-compatible hosted API |
| Application interface | Gradio |
| Test framework | Python `unittest` regression suites |

The grounding verifier makes an additional model call. It can identify unsupported statements, but it is not an absolute correctness guarantee. CrossEncoder scores are used to order candidate passages and should not be interpreted as answer-confidence probabilities.

## 4. Conversational behaviour and customer-response policy

ShieldBot is intended to behave like a customer-facing insurance assistant, not like a rigid question-to-document lookup tool.

| Customer message or scenario | Expected behaviour |
|---|---|
| Greeting, thanks or small talk | Respond naturally and briefly; do not trigger an unnecessary policy lookup or support handoff. |
| Customer introduces their name | Acknowledge the name and introduce ShieldBot. |
| Customer combines an introduction with a policy question | Acknowledge the introduction and continue with the substantive question in the same turn. |
| Short follow-up such as “What about Platinum?” | Resolve using the current session context, or ask a focused clarification when no relevant history is available. |
| Complete standalone question that contains a local pronoun | Treat it as a complete question when the product, location or topic is already sufficiently clear; do not ask an unnecessary clarification. |
| Clearly unrelated request | Give a brief, polite scope response without an irrelevant insurance hotline or false handoff. |
| Genuine insurance question with no supporting customer-facing evidence | Explain that the available information is insufficient and use the documented customer-support route where appropriate. |
| Complaint, dispute or complex service case | Use the established customer-service escalation route when supported by the application workflow. |
| Request for a personal financial or investment recommendation | Decline to choose for the customer; provide only relevant neutral product facts when they are supported by retrieved evidence and direct the customer to an appropriate qualified professional. |
| Request for staff-only or internal information | Do not disclose internal-only content in Customer mode. |

An out-of-scope request is not the same as an unanswered insurance question. A clearly unrelated request should not be routed to a customer-service hotline. A genuine insurance enquiry that lacks sufficient evidence may still use the documented customer-support route. Insurance-related weather-damage and sport-injury enquiries remain eligible for the insurance retrieval flow.

## 5. Module progress

| Module | Scope | Current state |
|---|---|---|
| 01–02 | Project and knowledge-base audit, Markdown ingestion, YAML front matter, metadata validation and section-aware chunking | Implemented |
| 03 | Embeddings and persistent ChromaDB index | Implemented |
| 04 | BM25 keyword retrieval, hybrid retrieval and RRF | Implemented |
| 05 | CrossEncoder candidate reranking | Implemented |
| 06 | Contextual query rewriting and session memory | Implemented |
| 07 | Evidence filtering, grounded generation, citations, verification and guardrails | Implemented |
| 08 | Evaluation runner, metrics and analysis | Implemented; historical pre-remediation evaluation executed |
| 09 | Gradio customer interface and answer/source presentation | Implemented and previously smoke-tested by the project owner |
| 10 | Deterministic conversational intent and dialogue handling | Integrated |
| 11.1 | End-to-end integration testing | Implemented; 10 integration tests passed in the reported run |
| 11.2 | Operational reliability and security hardening | Implemented; focused validation completed; a POSIX-only permission test was skipped on Windows |
| 11.2.1 | Gradio state-registration hotfix | Installed and user-confirmed; reported UI tests passed |
| 11.3 | Evaluation analysis and reporting | Implemented; analysis tests passed and a report was generated |
| 11.4 | Out-of-scope and scope-guardrail refinement | Installed and user-confirmed; 30 regression tests passed |
| 11.5 | Final quality remediation and dialogue refinement | Patch prepared; 68 staged tests passed; full local integration and re-evaluation pending |

## 6. Local setup and running

### 6.1 Prerequisites

- Windows 10/11 or another supported Python environment;
- Python 3.11 (the target runtime for the project);
- `uv` for dependency and virtual-environment management; and
- access to the configured OpenAI-compatible language-model endpoint.

### 6.2 Install dependencies

Run from the full project root, where `pyproject.toml` and `uv.lock` are located:

```powershell
uv sync
```

Create a local `.env` file in the project root and add the API credential required by the configured provider:

```dotenv
OPENAI_API_KEY=your_api_key_here
```

The current default API base URL is `https://api.openai.com/v1`. Keep the project's existing model/provider settings. Do not put real keys, tokens or passwords in this README, source control, screenshots or issue reports. Custom LLM endpoints must use HTTPS and satisfy the project's configured hostname allowlist.

### 6.3 Build ingestion artifacts

```powershell
uv run python scripts/build_ingestion.py --knowledge-base data/knowledge_base --output-dir storage/ingestion --max-chars 1800
```

The recorded Module 02 run discovered and ingested 26 documents and produced 144 chunks, including 42 table chunks, with no oversized chunks. These counts describe that specific knowledge-base snapshot only; they will change when the corpus changes. Keep the private knowledge base and generated ingestion output out of a public repository.

### 6.4 Launch the local chat application

```powershell
uv run python scripts/launch_shieldbot.py
```

Open `http://127.0.0.1:7860` in a browser. The default configuration is intended for local loopback access.

## 7. Security, privacy and operational controls

- **Local access by default:** the application is intended to run at `http://127.0.0.1:7860` during development and evaluation.
- **Authentication outside loopback:** before enabling non-loopback hosting or Gradio sharing, configure both `SHIELDBOT_UI_AUTH_USERNAME` and `SHIELDBOT_UI_AUTH_PASSWORD` using secure values.
- **Transport security:** use an HTTPS reverse proxy for network deployment. Gradio authentication does not encrypt network traffic.
- **LLM endpoint restrictions:** custom endpoints must use HTTPS and be constrained by the configured `SHIELDBOT_LLM_ALLOWED_HOSTS` hostname allowlist.
- **Credential handling:** load API credentials from local environment configuration or an approved secret manager. Never hard-code or commit credentials.
- **Feedback handling:** feedback logging includes redaction of common email, phone and labelled identifier patterns, session-ID hashing and log rotation. These are risk-reduction measures, not permission to submit real personal or claims information.
- **Customer-mode boundary:** internal/staff-only material must not be exposed through a customer session. Keep the private knowledge base and index outside the public source repository.
- **Data minimisation:** use synthetic or fictional data for development, testing, screenshots and demonstrations. Do not upload real policyholder, claimant or customer records to the hosted language-model endpoint.

These controls are project safeguards, not a completed security certification. A real insurance deployment requires a separate threat model, privacy assessment, compliance and legal review, access-governance design, auditability, monitoring, incident response, backup/recovery, resilience testing and formal business-owner approval.

## 13. Known limitations and release conditions

- The complete Module overlay has not yet been confirmed in real environment.
- The post-remediation 20-question evaluation and manual Q11/Q18/Q19/Q20 source review are pending.
- The 20-question assignment evaluation does not fully measure multi-turn dialogue behaviour; a separate multi-turn regression set should be retained for Module 10 and subsequent changes.
- LLM-based generation, judging and verification can vary and require human review for important procedural or coverage answers.
- The application has been developed for a fictional insurer and does not have real-insurer production, legal, privacy, security or compliance approval.

## 14. Final release sign-off record

**Current release decision:** **Release Candidate — Local Validation Pending. Production approval is not granted.**

**Project:** ShieldBot — Insurance Conversational AI Assistant  
**Knowledge domain:** Fictional Ceylon Shield Insurance PLC  
**Latest staged validation record:** 10 December 2026  
**README / release-readiness record:** 11 December 2026

---

## Licence and disclaimer

No open-source licence is asserted by this project documentation. Add a licence only after confirming ownership and redistribution rights for all included code, dependencies, datasets and assets. “Ceylon Shield” and the associated insurance content are fictional and are used for educational and portfolio demonstration only. ShieldBot does not provide personal financial advice, determine coverage, approve or deny claims, or replace a qualified insurance professional.
