"""Create embeddings for Module 02 chunks and persist them in ChromaDB."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shieldbot.embeddings import DEFAULT_MODEL_NAME, EmbeddingGenerator
from shieldbot.vectorstore import ChromaVectorStore


def load_chunk_records(path: Path) -> list[dict[str, Any]]:
    """Load and validate Module 02 JSONL records."""
    if not path.exists():
        raise FileNotFoundError(f"Chunk file not found: {path}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object.")

            chunk_id = str(record.get("chunk_id", "")).strip()
            text = record.get("text")
            metadata = record.get("metadata")

            if not chunk_id:
                raise ValueError(f"Line {line_number} has no chunk_id.")
            if chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id on line {line_number}: {chunk_id}")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Line {line_number} has empty or invalid text.")
            if not isinstance(metadata, dict):
                raise ValueError(f"Line {line_number} has invalid metadata.")

            seen_ids.add(chunk_id)
            records.append(record)

    if not records:
        raise ValueError(f"No chunk records were found in: {path}")
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed Module 02 chunks and store them in persistent ChromaDB."
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=Path("storage/ingestion/document_chunks.jsonl"),
        help="Path to Module 02 document_chunks.jsonl.",
    )
    parser.add_argument(
        "--database-path",
        type=Path,
        default=Path("storage/chroma_db"),
        help="Directory for the persistent Chroma database.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help="Sentence Transformers model ID.",
    )
    parser.add_argument(
        "--collection",
        default="shieldbot_knowledge",
        help="Chroma collection name.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu", help="Embedding device; default: cpu.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and recreate this collection before indexing.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    chunks_path = args.chunks_path.expanduser().resolve()
    database_path = args.database_path.expanduser().resolve()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero.")

    print("ShieldBot — Module 03: Embeddings and Vector Database")
    print("=" * 58)
    print(f"Chunk source : {chunks_path}")

    records = load_chunk_records(chunks_path)
    texts = [record["text"] for record in records]
    print(f"Chunks loaded: {len(records)}")

    print("\nLoading embedding model...")
    print(f"Model: {args.model}")
    print("Device:", args.device)
    generator = EmbeddingGenerator(model_name=args.model, device=args.device)
    print(f"Vector dimension: {generator.dimension}")
    print(f"Model maximum sequence length: {generator.max_seq_length} tokens")

    print("\nChecking input token lengths...")
    token_lengths = generator.token_lengths(texts)
    over_limit = [
        (records[index]["chunk_id"], length)
        for index, length in enumerate(token_lengths)
        if length > generator.max_seq_length
    ]
    print(f"Longest chunk: {max(token_lengths, default=0)} tokens")
    if over_limit:
        print(
            f"WARNING: {len(over_limit)} chunk(s) exceed the model's maximum "
            "sequence length and may be truncated by the model."
        )
        for chunk_id, length in over_limit[:10]:
            print(f"  {chunk_id}: {length} tokens")
        print("Review these chunks before treating the index as final.")
    else:
        print("All chunks are within the model's sequence length.")

    print("\nGenerating document embeddings...")
    embeddings = generator.embed_documents(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
    )
    print(f"Embeddings generated: {len(embeddings)}")

    store = ChromaVectorStore(
        persist_directory=database_path,
        collection_name=args.collection,
        embedding_model=args.model,
        embedding_dimension=generator.dimension,
        rebuild=args.rebuild,
    )
    result = store.upsert_records(records, embeddings, batch_size=64)

    summary = {
        "chunks_source": str(chunks_path),
        "database_path": str(database_path),
        "collection_name": args.collection,
        "embedding_model": args.model,
        "embedding_dimension": generator.dimension,
        "model_max_sequence_length": generator.max_seq_length,
        "chunks_indexed": result["records_upserted"],
        "stale_records_removed": result["stale_records_removed"],
        "collection_count": result["collection_count"],
        "distance_metric": "cosine",
        "device": args.device,
        "chunks_exceeding_model_limit": len(over_limit),
    }

    summary_path = PROJECT_ROOT / "storage" / "embeddings" / "embedding_index_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nIndexing summary")
    print("-" * 58)
    print(f"Records upserted : {result['records_upserted']}")
    print(f"Stale removed    : {result['stale_records_removed']}")
    print(f"Collection count : {result['collection_count']}")
    print(f"Database path    : {database_path}")
    print(f"Summary report   : {summary_path}")
    print("\nSUCCESS: Embeddings stored in persistent ChromaDB.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
