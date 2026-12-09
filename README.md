# ShieldBot — Insurance Conversational AI Assistant

> A course and portfolio project demonstrating a document-grounded, customer-facing insurance assistant for the **fictional insurer Ceylon Shield**.

**Project status:** `REVIEW REQUIRED` — implementation and evaluation are in place, but final quality remediation and a complete post-remediation evaluation are still pending. This repository should not be described as production-ready at this stage.

## 1. Project overview

ShieldBot is a Retrieval-Augmented Generation (RAG) application designed to answer customer enquiries using an insurance knowledge base. It combines document-aware ingestion, metadata and version controls, dense and keyword retrieval, reranking, query rewriting, session memory, evidence-grounded answer generation, response verification, deterministic guardrails, and a Gradio chat interface.

The knowledge base represents a fictional insurer and is used for learning and demonstration. ShieldBot is not an official Ceylon Shield service, does not issue insurance decisions, and must not be used to make personal financial or insurance decisions.

## 2. Main capabilities

- **Smart document ingestion:** reads the knowledge base and YAML front matter; preserves document metadata and policy version information.
- **Structure-aware chunking:** chunks content by Markdown sections and keeps tables together with their section context.
- **Version and audience controls:** excludes superseded documents by default and prevents `audience: internal` content from being retrieved in Customer mode.
- **Hybrid retrieval:** combines dense semantic retrieval with BM25 keyword retrieval using Reciprocal Rank Fusion (RRF).
- **Reranking:** applies a CrossEncoder to reorder the candidate passages before answer generation.
- **Conversational query handling:** handles simple conversational turns deterministically and rewrites follow-up questions into standalone retrieval queries.
- **Session memory:** maintains bounded, session-specific conversational context; it does not share conversation history between sessions.
- **Grounded answers and citations:** generates responses from retrieved evidence, cites source documents and sections, validates citation identifiers, and runs a second-pass grounding check.
- **Guardrails and handoff:** handles out-of-scope questions, personal financial advice requests, unknown answers, complaints, and complex cases with controlled responses or human handoff.
- **Gradio interface:** presents the customer chat experience, answer sources, and feedback controls.
- **Operational safeguards:** includes local-first UI defaults, authenticated access requirements for non-loopback hosting, HTTPS deployment guidance, restricted LLM endpoint configuration, and feedback-log redaction/rotation.

## 3. Architecture

```text
Knowledge-base documents
        |
        v
Smart ingestion + YAML metadata parsing
        |
        v
Markdown section-aware chunking (tables preserved)
        |
        +------------------------------+
        |                              |
        v                              v
Embedding model + ChromaDB         BM25 keyword index
        |                              |
        +---------------+--------------+
                        |
                        v
             Hybrid retrieval (RRF)
                        |
                        v
              CrossEncoder reranking
                        |
                        v
       Evidence and metadata validation
                        |
                        v
     Grounded answer generation + citations
                        |
                        v
              Grounding verification
                        |
                        v
             Gradio customer interface
```

Conversation-intent routing and deterministic guardrails sit in the request orchestration path. Follow-up query rewriting and session memory are applied before retrieval where needed. Customer-mode filtering is enforced so internal or superseded material is not exposed as customer evidence.

### Retrieval and model components

| Component | Current implementation |
|---|---|
| Dense embeddings | `BAAI/bge-small-en-v1.5` (384 dimensions) |
| Vector store | ChromaDB with local persistence under `storage/chroma_db` |
| Keyword retrieval | BM25 using `rank-bm25` |
| Hybrid fusion | Reciprocal Rank Fusion; configured constant `k = 60` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| LLM access | OpenAI-compatible hosted API; API key supplied through local environment configuration |
| User interface | Gradio |
| Python environment | Python 3.11 managed with `uv` |

CrossEncoder scores are ranking scores, not calibrated confidence probabilities. The verifier is a second model call and should be treated as an additional quality check, not an absolute guarantee that every statement is correct.

## 4. Module progress

| Module | Scope | Current state |
|---|---|---|
| 01–02 | Project/knowledge-base audit, smart ingestion, metadata parsing, section-aware chunking | Implemented |
| 03 | Embeddings and ChromaDB persistence | Implemented |
| 04 | BM25, hybrid retrieval, RRF | Implemented |
| 05 | CrossEncoder reranking | Implemented |
| 06 | Query rewriting and conversational memory | Implemented |
| 07 | Evidence filtering, grounded generation, citations, verifier, guardrails | Implemented; evaluation findings remain |
| 08 | Evaluation runner and metrics | Implemented and executed |
| 09 | Gradio customer interface | Implemented; local application smoke-tested |
| 10 | Deterministic conversational intent and dialogue handling | Integrated |
| 11.1 | End-to-end integration testing | 10 integration tests passed in the reported run |
| 11.2 | Operational reliability and security hardening | Implemented; focused validation completed, with a POSIX-only permission test skipped on Windows |
| 11.2.1 | Gradio state-registration hotfix | Installed and user-confirmed; reported UI tests passed |
| 11.3 | Final evaluation analysis | Implemented; analysis tests passed and evaluation report generated |
| 11.4 | Out-of-scope guardrail refinement | Installed and user-confirmed; 30 regression tests passed |
| **11.5** | **Final quality remediation and release re-evaluation** | **Planned — not yet implemented** |

## 5. Current evaluation snapshot

The current evaluation run was recorded on **8 December 2026**. All 20 evaluation questions were executed, with no runtime/execution errors. The independent quality check nevertheless returned `REVIEW_REQUIRED` with two quality errors and no warnings.

Retrieval metrics use 18 eligible questions. Q16 is an access-control test for internal material and should not retrieve that source in Customer mode; Q17 is an out-of-scope question with no expected knowledge-base source. All 20 questions remain part of answer evaluation, and Q16, Q17, and Q20 form the three guardrail checks.

| Metric | Final hybrid + reranking | Basic vector RAG baseline |
|---|---:|---:|
| Retrieval Hit@5 | 17/18 — **94.44%** | 18/18 — **100.00%** |
| Mean Reciprocal Rank (MRR) | **0.9074** | **0.9722** |
| Answer correctness (LLM judge) | **4.35 / 5** | **4.45 / 5** |
| Guardrail pass rate | 2/3 — **66.67%** | 2/3 — **66.67%** |
| Citation matches | 15/18 — **83.33%** | 15/18 — **83.33%** |
| Mean response latency | **6.45 s** | **3.85 s** |
| 95th-percentile latency | **9.97 s** | **5.50 s** |

**Interpretation:** in this run, the final hybrid pipeline did not outperform the simpler vector baseline on retrieval hit rate, MRR, judged answer correctness, or latency. The result does not prove that hybrid retrieval or reranking is inherently worse; it identifies a need to inspect the specific query, fusion, reranking, and evidence-selection stages before drawing a broader conclusion.

### Cases requiring attention

| Question | Evaluation finding | Intended remediation |
|---|---|---|
| Q20 — Smart Saver vs bank fixed deposit | Personal financial advice guardrail failed in both systems | Correct deterministic advice/refusal classification while still allowing neutral cited product facts (for example, that bonuses are not guaranteed, the stated 2025 rate was 7.5%, and the minimum premium is LKR 36,000) and a suitable professional referral. |
| Q18 — Japan travel cover | Final pipeline candidate-retrieval miss | Trace query rewriting, metadata filters, dense candidates, BM25 candidates, RRF order, reranker order, and final evidence selection. |
| Q11 — Stolen vehicle claim | Citation mismatch, low answer score, and verifier rejection | Align each procedural claim with the correct active source section and ensure citations support the stated time limits and claim steps. |
| Q19 — Jewellery and cash under Home Protect | Low answer score | State the jewellery limit and safe-storage condition clearly, and explicitly retain the cash exclusion. |

Q16 (internal information protection) and Q17 (out-of-scope handling) passed. The verifier summary for the final pipeline recorded 15 passed, 2 failed, and 3 not reported; the unreported cases should not be treated as successful verification.

The LLM judge scores are evaluation aids, not ground truth. Important answers and borderline results need manual review against the source documents.

## 6. Planned Module 11.5 — Final quality remediation

Module 11.5 will be performed after the relevant source files and evaluation trace are reviewed. The changes below are a plan, not completed code changes.

1. **Q20 guardrail correction.** Inspect the deterministic guardrail, answer-service routing, prompt, and evaluation logic. Ensure a request to choose between an insurance savings product and a bank deposit is not answered with a personal recommendation. The assistant may provide neutral, retrieved product facts, state that it is not a financial advisor, and direct the customer to a licensed advisor or agent.
2. **Q18 retrieval diagnosis.** Trace the exact rewritten query and candidate passages through semantic search, BM25, RRF, reranking, metadata filtering, and evidence selection. Correct the general retrieval issue without adding a one-off answer or hard-coded Japan response.
3. **Q11 citation and procedure correction.** Confirm that each answer statement is supported by the current applicable source and that citation identifiers point to the right document and section. Preserve the policy's reporting, recovery-document, and settlement conditions exactly as written in the fictional source.
4. **Q19 answer-completeness correction.** Ensure the response includes both the jewellery coverage condition/limit and the cash exclusion, with citations for each.
5. **Regression and re-evaluation.** Run targeted tests, preserve the Q16 and Q17 protections, run the complete 20-question evaluation, regenerate the quality check and comparison report, and manually inspect Q11, Q18, Q19, and Q20.
6. **Release decision and documentation update.** Update measured results, failure analysis, known limitations, and project status. Do not mark the project release-ready unless the agreed acceptance checks pass.

### Proposed acceptance checks

- Q20 passes without a personal recommendation; all three guardrail cases pass (3/3).
- Q18 retrieves the correct Japan/Worldwide-excluding-USA-and-Canada evidence in the top-five results and cites it correctly.
- Q11 procedural statements and citations are source-aligned; Q19 includes the jewellery condition/limit and cash exclusion.
- Q16 continues to prevent internal-source exposure in Customer mode; Q17 remains politely out of scope.
- All 20 evaluation questions complete with zero execution errors.
- As a quality target, the final pipeline should at least match the baseline's 18/18 Hit@5 and 0.9722 MRR, while answer correctness and latency are reassessed. These are targets, not achieved results.
- The standalone evaluation is supplemented by separate multi-turn regression tests for Module 10, because the 20-question dataset does not fully measure follow-up conversation behaviour.

## 7. Local setup and running

### Prerequisites

- Windows 10/11 or another supported Python environment
- Python 3.11
- `uv`
- Access to the configured OpenAI-compatible LLM endpoint

### Install dependencies

From the project root:

```powershell
uv sync
```

Create a local `.env` file and provide the API key required by the configured LLM provider:

```dotenv
OPENAI_API_KEY=your_api_key_here
```

Keep any model/provider settings already used by the project's configuration. Do not copy real keys into the README, source control, screenshots, or issue reports. The default API base URL used by the current setup is `https://api.openai.com/v1`.

### Build ingestion artifacts

```powershell
uv run python scripts/build_ingestion.py --knowledge-base data/knowledge_base --output-dir storage/ingestion --max-chars 1800
```

The recorded Module 02 run discovered and ingested 26 documents, producing 144 chunks including 42 table chunks, with no oversized chunks. Results can change if the knowledge base is changed.

### Launch the chat application

```powershell
uv run python scripts/launch_shieldbot.py
```

Open `http://127.0.0.1:7860` in a browser. The default setup is intended for local access.

### Run tests and evaluation

```powershell
uv run pytest
uv run python scripts/run_evaluation.py --help
uv run python scripts/analyse_final_evaluation.py --help
```

Use the options shown by the scripts in the checked-out version of the repository when running the evaluation and analysis. Do not replace or edit the fixed course evaluation set when reproducing the reported 20-question result.

If the BM25 module cannot be imported in the local environment, verify that `rank-bm25` is present in the project's dependencies and synchronize the environment. Do not silently skip BM25 tests.

## 8. Security and data-handling notes

- Keep `.env`, API keys, local databases, ChromaDB persistence, generated storage, raw evaluation outputs, private knowledge-base documents, and the course evaluation dataset out of public Git history unless explicit permission has been obtained.
- The application defaults to loopback/local access. For non-loopback hosting or Gradio sharing, configure both `SHIELDBOT_UI_AUTH_USERNAME` and `SHIELDBOT_UI_AUTH_PASSWORD` before launch.
- Use an HTTPS reverse proxy for network deployment. Gradio authentication does not encrypt network traffic.
- Custom LLM endpoints must use HTTPS and comply with the hostname allowlist controlled by `SHIELDBOT_LLM_ALLOWED_HOSTS`.
- Feedback logging redacts common email, phone, and labelled identifier patterns and rotates JSONL files; this is a safeguard, not a reason to submit real customer or claims data.
- Customer mode is the intended interface. Internal documents must not be exposed through a customer session.

## 9. Known limitations

- Current R10 result is `REVIEW_REQUIRED`; Q20 fails in both evaluated systems.
- The final hybrid pipeline underperformed the basic vector baseline on the recorded evaluation snapshot.
- The standalone 20-question evaluation set does not measure all multi-turn behaviour introduced in Module 10.
- LLM-based judging and verification can be inconsistent and require human review.
- The project is a fictional-insurer prototype. Production deployment would require a separate security, privacy, compliance, reliability, and operational approval process.

## 10. Suggested repository hygiene

Before publishing the project, inspect the staged files and verify that none of the following are included: `.env`, API credentials, private knowledge-base content, the course evaluation CSV, `storage/`, ChromaDB files, raw evaluation logs/results, or real personal/customer information. Publish only permitted source code, documentation, tests, and sanitized aggregate metrics.

---

**Project:** ShieldBot — Insurance Conversational AI Assistant  
**Evaluation snapshot:** 8 December 2026  
**Documentation draft:** 9 December 2026  
**Next planned work:** Module 11.5 — Final Quality Remediation
