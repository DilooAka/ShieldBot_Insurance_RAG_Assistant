"""Run customer-scoped hybrid search over ShieldBot's local indexes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shieldbot.embeddings import DEFAULT_MODEL_NAME, EmbeddingGenerator
from shieldbot.retrieval import HybridRetriever, KeywordSearchIndex, load_chunk_records
from shieldbot.vectorstore import ChromaVectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search ShieldBot using BM25 + vector search + RRF."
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
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--collection", default="shieldbot_knowledge")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=15)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument(
        "--show-channels",
        action="store_true",
        help="Also display the separate BM25 and vector result lists.",
    )
    return parser.parse_args()


def _print_result(result: dict, rank: int, score_label: str) -> None:
    metadata = result.get("metadata") or {}
    print("\n" + "-" * 72)
    print(f"Rank: {rank} | {score_label}")
    print("Chunk ID:", result.get("chunk_id"))
    print("Document:", metadata.get("title", "Unknown"))
    print("Document ID:", metadata.get("doc_id", "Unknown"))
    print("Section:", metadata.get("section_path_text", metadata.get("section_title", "Unknown")))
    print("Source:", metadata.get("source_path", "Unknown"))
    print("Effective date:", metadata.get("effective_date", "Not specified"))
    print("Retrieval channels:", ", ".join(result.get("retrieval_sources", [])) or "n/a")
    if result.get("vector_distance") is not None:
        print(f"Vector distance: {result['vector_distance']:.5f} (lower is closer)")
    if result.get("bm25_score") is not None:
        print(f"BM25 score: {result['bm25_score']:.5f} (higher is stronger within this query)")
    if result.get("rrf_score") is not None:
        print(f"RRF score: {result['rrf_score']:.6f} (higher ranks first)")
    print("\nEvidence:")
    print(str(result.get("text", ""))[:1400])


def main() -> int:
    args = parse_args()
    if args.top_k <= 0 or args.candidate_k <= 0 or args.rrf_k < 0:
        raise ValueError("top-k and candidate-k must be positive; rrf-k cannot be negative.")

    chunks_path = args.chunks_path.expanduser().resolve()
    database_path = args.database_path.expanduser().resolve()

    print("ShieldBot — Module 04: Hybrid Retrieval (Customer scope)")
    print("=" * 72)
    print("Question:", args.query)
    print("Loading structured chunk corpus for BM25...")
    records = load_chunk_records(chunks_path)
    keyword_index = KeywordSearchIndex(records)
    print(f"BM25 corpus: {len(records)} chunks")

    print("Loading embedding model and vector collection...")
    generator = EmbeddingGenerator(model_name=args.model, device=args.device)
    store = ChromaVectorStore(
        persist_directory=database_path,
        collection_name=args.collection,
        embedding_model=args.model,
        embedding_dimension=generator.dimension,
    )

    retriever = HybridRetriever(
        embedding_generator=generator,
        vector_store=store,
        keyword_index=keyword_index,
    )
    response = retriever.search_detailed(
        args.query,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        rrf_k=args.rrf_k,
    )

    print("\nHYBRID RESULTS — Reciprocal Rank Fusion")
    print("=" * 72)
    results = response["hybrid_results"]
    if not results:
        print("No customer-visible matching evidence was found.")
    for rank, result in enumerate(results, start=1):
        _print_result(result, rank, f"RRF={result['rrf_score']:.6f}")

    if args.show_channels:
        print("\n\nRAW VECTOR RESULTS")
        for rank, result in enumerate(response["vector_results"], start=1):
            distance = result.get("distance")
            _print_result(result, rank, f"distance={distance:.5f}" if distance is not None else "vector")

        print("\n\nRAW BM25 RESULTS")
        for rank, result in enumerate(response["keyword_results"], start=1):
            score = result.get("bm25_score", 0.0)
            _print_result(result, rank, f"BM25={score:.5f}")

    print("\nSearch complete. No answer has been generated; this module retrieves evidence only.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
