"""Demonstrate R7: rewrite a follow-up, then retrieve using the rewritten query."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shieldbot.conversation import (
    ChatMessage,
    ConversationalRetrievalService,
    InMemoryConversationMemory,
    QueryRewriter,
)
from shieldbot.embeddings import DEFAULT_MODEL_NAME, EmbeddingGenerator
from shieldbot.llm import OpenAICompatibleChatProvider
from shieldbot.reranking import (
    DEFAULT_RERANKER_MODEL,
    HybridRerankingPipeline,
    CrossEncoderReranker,
)
from shieldbot.retrieval import HybridRetriever, KeywordSearchIndex, load_chunk_records
from shieldbot.vectorstore import ChromaVectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Demonstrate follow-up query rewriting and customer-safe retrieval."
    )
    parser.add_argument(
        "--previous-question",
        default="What is the waiting period for Health Shield Plus Gold?",
    )
    parser.add_argument("--follow-up", default="What about Platinum?")
    parser.add_argument("--session-id", default="module06-demo-session")
    parser.add_argument("--chunks-path", type=Path, default=Path("storage/ingestion/document_chunks.jsonl"))
    parser.add_argument("--database-path", type=Path, default=Path("storage/chroma_db"))
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--collection", default="shieldbot_knowledge")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.top_k <= 0 or args.candidate_k < args.top_k:
        raise ValueError("Require candidate-k >= top-k > 0.")

    print("ShieldBot — Module 06: Query Rewriting + Conversation Memory")
    print("=" * 72)
    print("Loading LLM provider from .env...")
    provider = OpenAICompatibleChatProvider.from_environment()
    print("Chat model:", provider.model)
    print("Endpoint:", provider.base_url or "OpenAI API default endpoint")

    memory = InMemoryConversationMemory(max_messages=12, ttl_seconds=1800)
    memory.add_message(args.session_id, "user", args.previous_question)
    memory.add_message(
        args.session_id,
        "assistant",
        "I found the information relevant to that Health Shield Plus plan question. What would you like to compare next?",
    )

    print("\nLoading the existing Module 02–05 retrieval stack...")
    records = load_chunk_records(args.chunks_path)
    keyword_index = KeywordSearchIndex(records)
    embedding_generator = EmbeddingGenerator(
        model_name=args.embedding_model,
        device=args.device,
    )
    vector_store = ChromaVectorStore(
        persist_directory=args.database_path,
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
        device=args.device,
        batch_size=args.batch_size,
    )
    retrieval_pipeline = HybridRerankingPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
    )

    service = ConversationalRetrievalService(
        memory=memory,
        query_rewriter=QueryRewriter(provider),
        retrieval_pipeline=retrieval_pipeline,
    )

    print("\nPrevious customer question:")
    print(" ", args.previous_question)
    print("\nLatest follow-up:")
    print(" ", args.follow_up)

    turn = service.prepare_question(
        args.session_id,
        args.follow_up,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        batch_size=args.batch_size,
    )

    print("\nStandalone retrieval query:")
    print(" ", turn.rewrite.standalone_query or "Not generated")
    print("Follow-up detected:", turn.rewrite.is_follow_up)
    print("Rewrite source:", turn.rewrite.rewrite_source)

    if turn.needs_clarification:
        print("\nClarification required:")
        print(turn.rewrite.clarification_question)
        return 0

    print("\nFINAL RERANKED EVIDENCE")
    print("=" * 72)
    results = (turn.retrieval_response or {}).get("reranked_results", [])
    for rank, result in enumerate(results, start=1):
        metadata = result.get("metadata") or {}
        print("\n" + "-" * 72)
        print(f"Rank: {rank} | Rerank score: {result.get('rerank_score')}")
        print("Document:", metadata.get("title", "Unknown"))
        print("Section:", metadata.get("section_path_text", metadata.get("section_title", "Unknown")))
        print("Source:", metadata.get("source_path", "Unknown"))
        print("Evidence:")
        print(str(result.get("text", ""))[:1000])

    print("\nDemo complete. No final customer answer was generated in Module 06.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
