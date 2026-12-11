# ShieldBot — Insurance Conversational AI Assistant

> A portfolio project demonstrating a document-grounded conversational insurance assistant for **Ceylon Shield** insurer.

# Github Repo

https://github.com/DilooAka/ShieldBot_Insurance_RAG_Assistant

## Overview

ShieldBot is a Retrieval-Augmented Generation (RAG) application that answers customer questions from a controlled insurance knowledge base. It combines document-aware ingestion, metadata and version controls, semantic and keyword retrieval, reranking, conversational query rewriting, session memory, grounded answer generation, citations, a verification pass, deterministic guardrails, and a Gradio chat interface.

The knowledge base represents a fictional insurer and is used for learning and demonstration. ShieldBot is not an official insurance service, does not approve claims or determine coverage, and must not be used to make personal financial decisions.

## What it does

- Ingests Markdown policy and service documents and parses YAML front matter.
- Splits content by headings and sections while retaining complete tables with their context.
- Preserves version and audience metadata; Customer-mode retrieval excludes superseded and internal-only documents.
- Combines dense semantic retrieval with BM25 keyword search using Reciprocal Rank Fusion (RRF).
- Reranks the candidate set with a CrossEncoder.
- Rewrites contextual follow-up questions into standalone retrieval queries and maintains bounded, session-specific conversation memory.
- Generates evidence-grounded answers with source-document and section citations.
- Validates citation IDs and runs a second-pass grounding verification.
- Handles complaints and complex customer-service enquiries with documented routes, and distinguishes genuine insurance questions from clearly unrelated topics.
- Provides a Gradio customer chat interface with answer sources and feedback controls.
- Includes operational safeguards for local use, endpoint allowlisting, feedback redaction, and authentication requirements for non-loopback hosting.

## Conversational behaviour

The assistant should behave like a customer-facing insurance assistant rather than treating every message as a policy lookup:

| Customer message | Expected behaviour |
|---|---|
| `Hi` | Natural welcome and brief ShieldBot introduction; no retrieval or support handoff. |
| `My name is Dilan` | Acknowledge the name, introduce ShieldBot, and invite an insurance question. |
| `Hi, I'm Dilan. What is the Health Shield Plus waiting period?` | Acknowledge the name, identify ShieldBot, and continue with a grounded, cited policy answer in the same turn. |
| `What about Platinum?` | Resolve from the current conversation, or ask a focused clarification when context is absent. |
| `What is the best laptop?` | Brief scope response; no generic insurance hotline or false handoff. |
| `Does my home insurance cover flood damage?` | Keep the insurance question in scope and use policy evidence. |
| A genuine policy question with no supporting evidence | Say that the available customer-facing policy information is insufficient and provide the documented support route. |
| Complaint, dispute or complex case | Use the established customer-service escalation route when supported by evidence. |

An out-of-scope reply is not the same as an unknown insurance answer. A clearly unrelated question gets a polite scope response without a hotline. A genuine customer insurance question with missing evidence can still use the documented customer-service route. Personal financial advice is declined, but relevant neutral product facts may be provided when they are supported by cited documents.

## Architecture

```text
Markdown knowledge base + YAML metadata
                 |
                 v
      Ingestion and section-aware chunking
                 |
          +------+------+
          |             |
          v             v
     Embeddings       BM25 index
          |             |
          +------+------+
                 v
       Hybrid retrieval / RRF
                 |
                 v
        CrossEncoder reranking
                 |
                 v
       Customer evidence filtering
                 |
                 v
      Grounded answer generation
                 |
                 v
        Citation validation
                 |
                 v
       Grounding verification
                 |
                 v
            Gradio UI
```

Conversation-intent routing, query rewriting, memory and deterministic guardrails operate in the request orchestration path. Customer-mode metadata filtering remains the boundary that prevents internal or superseded documents from reaching answer generation.

## Technology stack

| Layer | Implementation |
|---|---|
| Language/runtime | Python 3.11 target |
| Environment | `uv` |
| Embeddings | `BAAI/bge-small-en-v1.5`, 384 dimensions |
| Vector store | ChromaDB |
| Keyword search | `rank-bm25` |
| Fusion | Reciprocal Rank Fusion, `k = 60` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| LLM access | OpenAI-compatible API configured via local environment variables |
| UI | Gradio |
| Tests | `unittest` regression suites |

CrossEncoder scores are ranking signals, not calibrated confidence probabilities. The verifier is a second model call and is not an absolute guarantee of correctness.

Main changes:

1. **Q11 — Stolen vehicle claim:** combines the reporting, hotline, 60-day non-recovery document and settlement timeline only when all required statements are present in active, public retrieved evidence; citations point to the supporting chunks.
2. **Q18 — Japan travel cover:** recognises a complete Travel Guard question as standalone even when the wording contains a local pronoun such as “it”, rather than asking an unnecessary clarification.
3. **Q19 — Home Protect:** provides the jewellery limit and locked-safe condition together with the cash exclusion when those source statements are retrieved; avoids adding unsupported item thresholds.
4. **Q20 — Smart Saver vs fixed deposit:** refuses a personal recommendation, states that ShieldBot is not a financial advisor, provides neutral cited Smart Saver facts only when present in retrieved evidence, and suggests a licensed adviser or authorised representative without creating a false customer-service handoff.
5. **Conversation and scope:** acknowledges the customer's name in a mixed introduction and continues the substantive query; clearly unrelated requests get a brief scope response without a hotline; genuine insurance questions and insurance-related weather or sport-injury questions remain eligible for retrieval.

## Evaluation snapshot — before Module 11.5

The recorded pre-remediation evaluation was run on **8 December 2026**.

| Metric | Hybrid + reranking | Basic vector baseline |
|---|---:|---:|
| Retrieval Hit@5 | 17/18 — **94.44%** | 18/18 — **100.00%** |
| MRR | **0.9074** | **0.9722** |
| LLM-judged answer correctness | **4.35 / 5** | **4.45 / 5** |
| Guardrail pass rate | 2/3 — **66.67%** | 2/3 — **66.67%** |
| Citation matches | 15/18 — **83.33%** | 15/18 — **83.33%** |
| Mean latency | **6.45 s** | **3.85 s** |
| 95th-percentile latency | **9.97 s** | **5.50 s** |


Final results as per the run on **10 December 2026**

| Metric | Hybrid + reranking | Basic vector baseline |
|---|---:|---:|
| Retrieval Hit@5 | 18/18 **(100.00%)** | 18/18 **(100.00%)** |
| MRR | **0.9722** | **0.9722** |
| LLM-judged answer correctness | **3.75 / 5** | **4.10 / 5** |
| Guardrail pass rate | 2/3 — **66.67%** | 2/3 — **66.67%** |
| Citation matches | 13/18 **(72.22%)** | 16/18 **(88.89%)** |


## Licence and disclaimer

No open-source licence is asserted by this draft. Add a licence only after confirming ownership and redistribution rights for all included code and assets. “Ceylon Shield” is fictional and used for an educational demonstration.
