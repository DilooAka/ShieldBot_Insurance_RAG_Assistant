"""Run the complete ShieldBot conversation -> retrieval -> grounded answer flow."""

from __future__ import annotations

import argparse
from pathlib import Path
import os
import sys
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shieldbot.answering import (  # noqa: E402
    EvidenceBuilder,
    GroundedAnswerGenerator,
    GroundingVerifier,
    ShieldBotConversationService,
)
from shieldbot.conversation import InMemoryConversationMemory, QueryRewriter  # noqa: E402
from shieldbot.conversation.retrieval_service import ConversationalRetrievalService  # noqa: E402
from shieldbot.embeddings import DEFAULT_MODEL_NAME, EmbeddingGenerator  # noqa: E402
from shieldbot.llm import OpenAICompatibleChatProvider  # noqa: E402
from shieldbot.reranking import (  # noqa: E402
    DEFAULT_RERANKER_MODEL,
    CrossEncoderReranker,
    HybridRerankingPipeline,
)
from shieldbot.retrieval import HybridRetriever, KeywordSearchIndex, load_chunk_records  # noqa: E402
from shieldbot.vectorstore import ChromaVectorStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Demonstrate ShieldBot grounded answer generation and guardrails."
    )
    parser.add_argument(
        "--question",
        default="What is the waiting period for pre-existing conditions under Health Shield Plus?",
    )
    parser.add_argument(
        "--previous-question",
        default=None,
        help="Optional first question to establish session context before the main question.",
    )
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--chunks-path", type=Path, default=Path("storage/ingestion/document_chunks.jsonl"))
    parser.add_argument("--database-path", type=Path, default=Path("storage/chroma_db"))
    parser.add_argument("--collection", default="shieldbot_knowledge")
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reranker-device", default="cpu")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=15)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--skip-grounding-verification",
        action="store_true",
        help="Demo only: disable the second model call. Not recommended for normal use.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.top_k <= 0 or args.candidate_k < args.top_k:
        raise ValueError("Require candidate-k >= top-k > 0.")

    chunks_path = args.chunks_path.expanduser().resolve()
    database_path = args.database_path.expanduser().resolve()
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Ingestion output not found: {chunks_path}. Run Module 02 first."
        )
    if not database_path.exists():
        raise FileNotFoundError(
            f"Chroma database not found: {database_path}. Build it with Module 03 first."
        )

    print("ShieldBot — Module 07: Grounded Answers & Guardrails")
    print("=" * 72)
    print("Loading hosted OpenAI provider...")
    provider = OpenAICompatibleChatProvider.from_environment()
    print("Configured model:", provider.model)

    print("Loading Module 04/05 retrieval stack...")
    chunk_records = load_chunk_records(chunks_path)
    keyword_index = KeywordSearchIndex(chunk_records)
    embedding_generator = EmbeddingGenerator(model_name=args.embedding_model, device=args.device)
    vector_store = ChromaVectorStore(
        persist_directory=database_path,
        collection_name=args.collection,
        embedding_model=args.embedding_model,
        embedding_dimension=embedding_generator.dimension,
    )
    hybrid_retriever = HybridRetriever(
        embedding_generator=embedding_generator,
        vector_store=vector_store,
        keyword_index=keyword_index,
    )
    reranker = CrossEncoderReranker(
        model_name=args.reranker_model,
        device=args.reranker_device,
        batch_size=args.batch_size,
    )
    retrieval_pipeline = HybridRerankingPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
    )

    memory = InMemoryConversationMemory(max_messages=12, ttl_seconds=1800)
    query_rewriter = QueryRewriter(provider)
    conversational_retrieval = ConversationalRetrievalService(
        memory=memory,
        query_rewriter=query_rewriter,
        retrieval_pipeline=retrieval_pipeline,
    )
    answer_generator = GroundedAnswerGenerator(
        provider,
        max_output_tokens=int(os.getenv("SHIELDBOT_ANSWER_MAX_OUTPUT_TOKENS", "700")),
    )
    verifier_enabled = (
        os.getenv("SHIELDBOT_ANSWER_REQUIRE_VERIFICATION", "true").strip().casefold()
        not in {"0", "false", "no", "off"}
    ) and not args.skip_grounding_verification
    verifier = (
        GroundingVerifier(
            provider,
            max_output_tokens=int(os.getenv("SHIELDBOT_VERIFIER_MAX_OUTPUT_TOKENS", "350")),
        )
        if verifier_enabled
        else None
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
        require_grounding_verification=verifier_enabled,
        evidence_builder=evidence_builder,
    )

    session_id = args.session_id or f"demo-{uuid.uuid4()}"
    print("\nSession:", session_id)
    if args.previous_question:
        print("Establishing context with:", args.previous_question)
        first = assistant.ask(
            session_id,
            args.previous_question,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            rrf_k=args.rrf_k,
            batch_size=args.batch_size,
        )
        print("Context turn status:", first.status)
    print("Customer question:", args.question)
    print("Processing... (answer generation" + (" + grounding review)" if verifier_enabled else ")"))
    response = assistant.ask(
        session_id,
        args.question,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        rrf_k=args.rrf_k,
        batch_size=args.batch_size,
    )

    print("\n" + "=" * 72)
    print("STATUS:", response.status)
    print("\nSHIELDBOT RESPONSE\n")
    print(response.answer)
    print("\nSOURCES")
    if response.sources:
        for index, source in enumerate(response.sources, start=1):
            print(f"[{index}] {source.title} — {source.section}")
            print(f"    Document ID: {source.doc_id} | Version: {source.version} | Effective: {source.effective_date}")
    else:
        print("No policy source citation applies to this response.")
    print("\nGrounding verification:", response.verification_passed)
    print("Human handoff recommended:", response.handoff_recommended)
    if response.standalone_query:
        print("Standalone retrieval query:", response.standalone_query)
    if response.diagnostics:
        print("Internal diagnostics:", response.diagnostics)
    print("\nNote: CrossEncoder scores are ranking signals, not answer confidence.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
