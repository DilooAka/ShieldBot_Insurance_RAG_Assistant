"""Inspect collection size, metadata and one stored embedding vector."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the ShieldBot Chroma index.")
    parser.add_argument("--database-path", type=Path, default=Path("storage/chroma_db"))
    parser.add_argument("--collection", default="shieldbot_knowledge")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError("ChromaDB is not installed. Run: uv add chromadb") from exc

    database_path = args.database_path.expanduser().resolve()
    if not database_path.exists():
        raise FileNotFoundError(f"Chroma database directory not found: {database_path}")

    client = chromadb.PersistentClient(path=str(database_path))
    names = {
        item if isinstance(item, str) else item.name
        for item in client.list_collections()
    }
    if args.collection not in names:
        raise ValueError(
            f"Collection '{args.collection}' does not exist. Build the vector index first."
        )

    collection = client.get_collection(name=args.collection)
    print("ShieldBot — Vector Database Inspection")
    print("=" * 58)
    print("Database path:", database_path)
    print("Collection:", args.collection)
    print("Record count:", collection.count())
    print("Collection metadata:", collection.metadata)

    first = collection.get(limit=1, include=["metadatas"])
    ids = first.get("ids", [])
    if not ids:
        print("Collection is empty.")
        return 0

    sample = collection.get(
        ids=[ids[0]],
        include=["embeddings", "documents", "metadatas"],
    )
    vector = sample.get("embeddings")
    if vector is not None and len(vector):
        embedding = vector[0].tolist() if hasattr(vector[0], "tolist") else list(vector[0])
        print("\nSample chunk ID:", ids[0])
        print("Vector dimensions:", len(embedding))
        print("First 10 vector values:", [round(float(x), 6) for x in embedding[:10]])
        print("Sample metadata:", sample.get("metadatas", [{}])[0])
        print("Sample text:", (sample.get("documents", [""])[0] or "")[:300])
    else:
        print("No embedding vector was returned for the sample record.")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
