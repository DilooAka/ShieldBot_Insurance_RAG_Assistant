"""Run customer-scoped hybrid retrieval followed by CrossEncoder reranking."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shieldbot.embeddings import DEFAULT_MODEL_NAME, EmbeddingGenerator
from shieldbot.reranking import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_RERANKER_MODEL,
    CrossEncoderReranker,
    HybridRerankingPipeline,
)
from shieldbot.retrieval import HybridRetriever, KeywordSearchIndex, load_chunk_records
from shieldbot.vectorstore import ChromaVectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ShieldBot hybrid retrieval followed by CrossEncoder reranking."
    )
    parser.add_argument("--query", required=True, help="Customer question to search.")
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=Path("storage/ingestion/document_chunks.jsonl"),
    )
    parser.add_argument(
        "--database-path",
        type=Path,
        default=Path("storage/chroma_db"),
    )
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--collection", default="shieldbot_knowledge")
    parser.add_argument("--device", default="cpu", help="Device for embedding model.")
    parser.add_argument(
        "--reranker-device",
        default="cpu",
        help="Device for CrossEncoder model (cpu or cuda when available).",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Final reranked results.")
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=15,
        help="Hybrid candidates scored by the CrossEncoder.",
    )
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument(
        "--show-candidates",
        action="store_true",
        help="Display the RRF order before reranking for comparison.",
    )
    return parser.parse_args()


def _print_result(result: dict, rank: int, *, reranked: bool) -> None:
    metadata = result.get("metadata") or {}
    if reranked:
        score = result.get("rerank_score")
        score_label = (
            f"CrossEncoder raw score={score:.5f} (ranking signal, not confidence)"
            if score is not None else "CrossEncoder score unavailable"
        )
    else:
        score = result.get("rrf_score")
        score_label = f"RRF={score:.6f}" if score is not None else "RRF score unavailable"

    print("\n" + "-" * 76)
    print(f"Rank: {rank} | {score_label}")
    print("Chunk ID:", result.get("chunk_id"))
    print("Document:", metadata.get("title", "Unknown"))
    print("Document ID:", metadata.get("doc_id", "Unknown"))
    print("Section:", metadata.get("section_path_text", metadata.get("section_title", "Unknown")))
    print("Source:", metadata.get("source_path", "Unknown"))
    print("Effective date:", metadata.get("effective_date", "Not specified"))
    if result.get("retrieval_sources"):
        print("Retrieval channels:", ", ".join(result["retrieval_sources"]))
    if result.get("rrf_score") is not None:
        print(f"Original RRF score: {result['rrf_score']:.6f}")
    print("\nEvidence:")
    print(str(result.get("text", ""))[:1400])


def main() -> int:
    args = parse_args()
    if args.top_k <= 0 or args.candidate_k <= 0 or args.candidate_k < args.top_k:
        raise ValueError("Require candidate-k >= top-k > 0.")
    if args.rrf_k < 0 or args.batch_size <= 0 or args.max_length <= 0:
        raise ValueError("rrf-k cannot be negative; batch-size and max-length must be positive.")

    chunks_path = args.chunks_path.expanduser().resolve()
    database_path = args.database_path.expanduser().resolve()

    print("ShieldBot — Module 05: Hybrid Retrieval + CrossEncoder Reranking")
    print("=" * 76)
    print("Question:", args.query)
    print("Loading structured chunk corpus for BM25...")
    records = load_chunk_records(chunks_path)
    keyword_index = KeywordSearchIndex(records)
    print(f"BM25 corpus: {len(records)} chunks")

    print("Loading embedding model and persistent vector collection...")
    embedding_generator = EmbeddingGenerator(
        model_name=args.embedding_model,
        device=args.device,
    )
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

    print("Loading CrossEncoder reranker...")
    print("Reranker model:", args.reranker_model)
    print("Reranker device:", args.reranker_device)
    reranker = CrossEncoderReranker(
        model_name=args.reranker_model,
        device=args.reranker_device,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    pipeline = HybridRerankingPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
    )

    response = pipeline.search_detailed(
        args.query,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        rrf_k=args.rrf_k,
        batch_size=args.batch_size,
    )

    if args.show_candidates:
        print("\nRRF CANDIDATES — BEFORE CROSS-ENCODER RERANKING")
        print("=" * 76)
        for rank, result in enumerate(response["candidate_results"], start=1):
            _print_result(result, rank, reranked=False)

    print("\nFINAL RESULTS — AFTER CROSS-ENCODER RERANKING")
    print("=" * 76)
    for rank, result in enumerate(response["reranked_results"], start=1):
        _print_result(result, rank, reranked=True)

    print("\nReranking complete.")
    print(
        f"Candidates scored: {len(response['candidate_results'])} | "
        f"Final results: {len(response['reranked_results'])}"
    )
    print("Note: CrossEncoder scores are ranking signals, not answer-confidence percentages.")
    print("No final customer answer has been generated by this module.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
