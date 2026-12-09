"""Run a customer-safe semantic search against the ShieldBot vector index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shieldbot.embeddings import DEFAULT_MODEL_NAME, EmbeddingGenerator
from shieldbot.vectorstore import ChromaVectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search the ShieldBot Chroma index.")
    parser.add_argument("--query", required=True, help="Customer question to search for.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--database-path", type=Path, default=Path("storage/chroma_db"))
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--collection", default="shieldbot_knowledge")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k must be greater than zero.")

    print("ShieldBot — Semantic Search (Customer scope)")
    print("=" * 58)
    print("Question:", args.query)

    generator = EmbeddingGenerator(model_name=args.model, device=args.device)
    store = ChromaVectorStore(
        persist_directory=args.database_path,
        collection_name=args.collection,
        embedding_model=args.model,
        embedding_dimension=generator.dimension,
    )

    query_vector = generator.embed_query(args.query)

    # The default customer search is restricted to active, public documents.
    # Do not expose a free-form audience/status filter in a public UI.
    customer_filter = {
        "$and": [
            {"status": "active"},
            {"audience": "public"},
        ]
    }

    results = store.query(
        query_vector,
        top_k=args.top_k,
        where=customer_filter,
    )

    if not results:
        print("\nNo matching customer-visible evidence was found.")
        return 0

    print(f"\nTop {len(results)} results (cosine distance; lower is closer):")
    for index, result in enumerate(results, start=1):
        metadata = result["metadata"]
        print("\n" + "-" * 58)
        print(f"Rank: {index} | Distance: {result['distance']:.4f}")
        print("Chunk ID:", result["chunk_id"])
        print("Document:", metadata.get("title", "Unknown"))
        print("Document ID:", metadata.get("doc_id", "Unknown"))
        print("Section:", metadata.get("section_path_text", metadata.get("section_title", "Unknown")))
        print("Effective date:", metadata.get("effective_date", "Not specified"))
        print("Source:", metadata.get("source_path", "Unknown"))
        print("Audience:", metadata.get("audience", "Unknown"))
        print("Status:", metadata.get("status", "Unknown"))
        print("\nEvidence:")
        print(result["text"][:1400])

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
