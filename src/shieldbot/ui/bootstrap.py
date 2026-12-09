"""Build the validated Module 03–07 customer runtime for the Gradio app."""

from __future__ import annotations

from dataclasses import dataclass
import os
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


@dataclass(frozen=True)
class ShieldBotAppRuntime:
    assistant: ShieldBotConversationService
    provider_model: str
    embedding_model: str
    reranker_model: str
    verification_enabled: bool
    chunk_count: int


def _resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().casefold() not in {"0", "false", "no", "off"}


def build_customer_runtime(
    *,
    project_root: str | Path,
    chunks_path: str | Path = "storage/ingestion/document_chunks.jsonl",
    database_path: str | Path = "storage/chroma_db",
    collection: str = "shieldbot_knowledge",
    embedding_model: str = DEFAULT_MODEL_NAME,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
    device: str = "cpu",
    reranker_device: str = "cpu",
    batch_size: int = 16,
) -> ShieldBotAppRuntime:
    """Load all heavy models/indexes once and enforce verified Customer mode.

    This builder deliberately never exposes a staff/internal-mode parameter.
    The existing Module 04/05 customer retrieval filters and Module 07 evidence
    validation remain the access-control boundary.
    """
    root = Path(project_root).expanduser().resolve()
    chunks_file = _resolve_path(root, chunks_path)
    database_dir = _resolve_path(root, database_path)

    if not chunks_file.is_file():
        raise FileNotFoundError(
            f"Module 02 ingestion output is missing: {chunks_file}. Run the ingestion build first."
        )
    if not database_dir.exists():
        raise FileNotFoundError(
            f"Module 03 Chroma database is missing: {database_dir}. Build the vector index first."
        )
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    # Load the project-root .env before checking the customer-facing verifier flag.
    # The provider adapter also loads dotenv, but we need the explicit project path
    # first so launching from another working directory cannot miss this setting.
    try:
        from dotenv import load_dotenv
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("python-dotenv is required. Run: uv add python-dotenv") from exc
    load_dotenv(dotenv_path=root / ".env", override=False)

    # Module 07 verification is mandatory in the customer-facing interface.
    verification_enabled = _env_bool("SHIELDBOT_ANSWER_REQUIRE_VERIFICATION", True)
    if not verification_enabled:
        raise RuntimeError(
            "The Gradio customer UI requires grounding verification. "
            "Set SHIELDBOT_ANSWER_REQUIRE_VERIFICATION=true in .env."
        )

    provider = OpenAICompatibleChatProvider.from_environment()
    chunk_records = load_chunk_records(chunks_file)
    if not chunk_records:
        raise RuntimeError("The Module 02 chunk file contains no usable records.")

    keyword_index = KeywordSearchIndex(chunk_records)
    embedding_generator = EmbeddingGenerator(model_name=embedding_model, device=device)
    vector_store = ChromaVectorStore(
        persist_directory=database_dir,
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
    retrieval_pipeline = HybridRerankingPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
    )

    memory = InMemoryConversationMemory(max_messages=12, ttl_seconds=1800)
    conversational_retrieval = ConversationalRetrievalService(
        memory=memory,
        query_rewriter=QueryRewriter(provider),
        retrieval_pipeline=retrieval_pipeline,
    )
    answer_generator = GroundedAnswerGenerator(
        provider,
        max_output_tokens=int(os.getenv("SHIELDBOT_ANSWER_MAX_OUTPUT_TOKENS", "700")),
    )
    verifier = GroundingVerifier(
        provider,
        max_output_tokens=int(os.getenv("SHIELDBOT_VERIFIER_MAX_OUTPUT_TOKENS", "350")),
    )
    evidence_builder = EvidenceBuilder(
        max_chunks=int(os.getenv("SHIELDBOT_ANSWER_MAX_EVIDENCE_CHUNKS", "5")),
        max_total_chars=int(os.getenv("SHIELDBOT_ANSWER_MAX_EVIDENCE_TOTAL_CHARS", "12000")),
        max_chunk_chars=int(os.getenv("SHIELDBOT_ANSWER_MAX_EVIDENCE_CHUNK_CHARS", "4500")),
    )
    assistant = ShieldBotConversationService(
        conversational_retrieval=conversational_retrieval,
        answer_generator=answer_generator,
        grounding_verifier=verifier,
        require_grounding_verification=True,
        evidence_builder=evidence_builder,
        contact_retriever=retrieval_pipeline,
    )

    return ShieldBotAppRuntime(
        assistant=assistant,
        provider_model=provider.model,
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        verification_enabled=True,
        chunk_count=len(chunk_records),
    )
