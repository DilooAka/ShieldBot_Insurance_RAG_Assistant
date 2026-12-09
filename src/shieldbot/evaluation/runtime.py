"""Build the validated Module 03–07 runtime for Module 08 evaluation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shieldbot.answering import (
    EvidenceBuilder,
    GroundedAnswerGenerator,
    GroundingVerifier,
    ShieldBotConversationService,
)
from shieldbot.conversation import InMemoryConversationMemory, QueryRewriter
from shieldbot.conversation.retrieval_service import ConversationalRetrievalService
from shieldbot.embeddings import DEFAULT_MODEL_NAME, EmbeddingGenerator
from shieldbot.llm import OpenAICompatibleChatProvider
from shieldbot.reranking import DEFAULT_RERANKER_MODEL, CrossEncoderReranker, HybridRerankingPipeline
from shieldbot.retrieval import HybridRetriever, KeywordSearchIndex, load_chunk_records
from shieldbot.vectorstore import ChromaVectorStore

from .adapters import BasicVectorOnlyPipeline, PassthroughQueryRewriter, RecordingRetrievalPipeline


@dataclass
class EvaluationRuntime:
    provider: Any
    embedding_generator: Any
    vector_store: Any
    final_assistant: Any
    final_capture: RecordingRetrievalPipeline
    baseline_assistant: Any | None
    baseline_capture: RecordingRetrievalPipeline | None
    embedding_model: str
    reranker_model: str
    verification_enabled: bool


def _make_assistant(
    *,
    provider: Any,
    retrieval_capture: RecordingRetrievalPipeline,
    use_query_rewriter: bool,
    verification_enabled: bool,
) -> Any:
    memory = InMemoryConversationMemory(max_messages=12, ttl_seconds=1800)
    query_rewriter = QueryRewriter(provider) if use_query_rewriter else PassthroughQueryRewriter()
    conversational_retrieval = ConversationalRetrievalService(
        memory=memory,
        query_rewriter=query_rewriter,
        retrieval_pipeline=retrieval_capture,
    )
    verifier = GroundingVerifier(provider) if verification_enabled else None
    evidence_builder = EvidenceBuilder(
        max_chunks=int(os.getenv("SHIELDBOT_ANSWER_MAX_EVIDENCE_CHUNKS", "5")),
        max_total_chars=int(os.getenv("SHIELDBOT_ANSWER_MAX_EVIDENCE_TOTAL_CHARS", "12000")),
        max_chunk_chars=int(os.getenv("SHIELDBOT_ANSWER_MAX_EVIDENCE_CHUNK_CHARS", "4500")),
    )
    return ShieldBotConversationService(
        conversational_retrieval=conversational_retrieval,
        answer_generator=GroundedAnswerGenerator(provider),
        grounding_verifier=verifier,
        require_grounding_verification=verification_enabled,
        evidence_builder=evidence_builder,
        contact_retriever=retrieval_capture,
    )


def build_evaluation_runtime(
    *,
    project_root: str | Path,
    chunks_path: str | Path | None = None,
    database_path: str | Path | None = None,
    collection: str = "shieldbot_knowledge",
    embedding_model: str = DEFAULT_MODEL_NAME,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
    device: str = "cpu",
    reranker_device: str = "cpu",
    batch_size: int = 16,
    include_baseline: bool = False,
    skip_grounding_verification: bool = False,
) -> EvaluationRuntime:
    root = Path(project_root).expanduser().resolve()
    chunks = Path(chunks_path or root / "storage/ingestion/document_chunks.jsonl").expanduser().resolve()
    database = Path(database_path or root / "storage/chroma_db").expanduser().resolve()
    if not chunks.is_file():
        raise FileNotFoundError(f"Module 02 chunk file not found: {chunks}")
    if not database.exists():
        raise FileNotFoundError(f"Module 03 Chroma database not found: {database}")

    provider = OpenAICompatibleChatProvider.from_environment()
    chunk_records = load_chunk_records(chunks)
    keyword_index = KeywordSearchIndex(chunk_records)
    embedding_generator = EmbeddingGenerator(model_name=embedding_model, device=device)
    vector_store = ChromaVectorStore(
        persist_directory=database,
        collection_name=collection,
        embedding_model=embedding_model,
        embedding_dimension=embedding_generator.dimension,
    )
    hybrid_retriever = HybridRetriever(
        embedding_generator=embedding_generator,
        vector_store=vector_store,
        keyword_index=keyword_index,
    )
    reranker = CrossEncoderReranker(
        model_name=reranker_model,
        device=reranker_device,
        batch_size=batch_size,
    )
    final_pipeline = RecordingRetrievalPipeline(
        HybridRerankingPipeline(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
        )
    )

    verification_enabled = (
        os.getenv("SHIELDBOT_ANSWER_REQUIRE_VERIFICATION", "true").strip().casefold()
        not in {"0", "false", "no", "off"}
    ) and not skip_grounding_verification

    final_assistant = _make_assistant(
        provider=provider,
        retrieval_capture=final_pipeline,
        use_query_rewriter=True,
        verification_enabled=verification_enabled,
    )

    baseline_assistant = None
    baseline_capture = None
    if include_baseline:
        baseline_capture = RecordingRetrievalPipeline(
            BasicVectorOnlyPipeline(
                embedding_generator=embedding_generator,
                vector_store=vector_store,
            )
        )
        baseline_assistant = _make_assistant(
            provider=provider,
            retrieval_capture=baseline_capture,
            use_query_rewriter=False,
            verification_enabled=verification_enabled,
        )

    return EvaluationRuntime(
        provider=provider,
        embedding_generator=embedding_generator,
        vector_store=vector_store,
        final_assistant=final_assistant,
        final_capture=final_pipeline,
        baseline_assistant=baseline_assistant,
        baseline_capture=baseline_capture,
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        verification_enabled=verification_enabled,
    )
