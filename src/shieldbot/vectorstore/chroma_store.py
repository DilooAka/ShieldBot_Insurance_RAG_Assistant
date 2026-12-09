"""Persistent ChromaDB storage and query operations for ShieldBot."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .metadata_utils import to_chroma_metadata


class ChromaVectorStore:
    """A small application-level wrapper around a persistent Chroma collection."""

    def __init__(
        self,
        *,
        persist_directory: str | Path,
        collection_name: str,
        embedding_model: str,
        embedding_dimension: int,
        rebuild: bool = False,
    ) -> None:
        if not collection_name.strip():
            raise ValueError("collection_name cannot be empty.")
        if embedding_dimension <= 0:
            raise ValueError("embedding_dimension must be greater than zero.")

        try:
            import chromadb
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "ChromaDB is not installed. Run: uv add chromadb"
            ) from exc

        self.persist_directory = Path(persist_directory).expanduser().resolve()
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.embedding_dimension = int(embedding_dimension)

        self.client = chromadb.PersistentClient(path=str(self.persist_directory))

        if rebuild:
            existing_names = set()
            for item in self.client.list_collections():
                existing_names.add(item if isinstance(item, str) else item.name)
            if collection_name in existing_names:
                self.client.delete_collection(name=collection_name)

        expected_metadata = {
            "hnsw:space": "cosine",
            "embedding_model": embedding_model,
            "embedding_dimension": int(embedding_dimension),
            "index_schema_version": 1,
        }
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata=expected_metadata,
        )

        actual_metadata = self.collection.metadata or {}
        for key in ("embedding_model", "embedding_dimension", "hnsw:space"):
            actual_value = actual_metadata.get(key)
            expected_value = expected_metadata[key]
            if actual_value != expected_value:
                raise ValueError(
                    "The existing Chroma collection was created with a different "
                    f"{key}: {actual_value!r}. Expected {expected_value!r}. "
                    "Re-run the index builder with --rebuild to recreate this "
                    "collection using the selected embedding model."
                )

    def upsert_records(
        self,
        records: list[dict[str, Any]],
        embeddings: list[list[float]],
        *,
        batch_size: int = 64,
    ) -> dict[str, int]:
        """Upsert chunks in batches and remove stale IDs from an older index."""
        if not records:
            raise ValueError("No chunk records were supplied.")
        if len(records) != len(embeddings):
            raise ValueError("Records and embeddings must have equal lengths.")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for position, (record, vector) in enumerate(zip(records, embeddings)):
            chunk_id = str(record.get("chunk_id", "")).strip()
            text = record.get("text")
            metadata = record.get("metadata", {})

            if not chunk_id:
                raise ValueError(f"Record at position {position} has no chunk_id.")
            if chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id found: {chunk_id}")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Record {chunk_id} has empty or invalid text.")
            if len(vector) != self.embedding_dimension:
                raise ValueError(
                    f"Record {chunk_id} has vector dimension {len(vector)}; "
                    f"expected {self.embedding_dimension}."
                )

            seen_ids.add(chunk_id)
            ids.append(chunk_id)
            documents.append(text)
            metadatas.append(to_chroma_metadata(metadata))

        # Remove records that are no longer present in the source JSONL file.
        # This keeps the persisted collection aligned with the current index.
        existing = self.collection.get(include=["metadatas"])
        existing_ids = set(existing.get("ids", []))
        stale_ids = sorted(existing_ids - seen_ids)
        for start in range(0, len(stale_ids), batch_size):
            self.collection.delete(ids=stale_ids[start : start + batch_size])

        for start in range(0, len(records), batch_size):
            end = start + batch_size
            self.collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )

        return {
            "records_received": len(records),
            "records_upserted": len(records),
            "stale_records_removed": len(stale_ids),
            "collection_count": int(self.collection.count()),
        }

    def query(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return nearest chunks. Chroma cosine distance: lower is closer."""
        if len(query_embedding) != self.embedding_dimension:
            raise ValueError(
                f"Query vector has {len(query_embedding)} dimensions; "
                f"expected {self.embedding_dimension}."
            )
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if self.collection.count() == 0:
            return []

        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        rows: list[dict[str, Any]] = []
        for chunk_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "text": document or "",
                    "metadata": metadata or {},
                    "distance": float(distance),
                }
            )
        return rows

    def count(self) -> int:
        """Return the number of records in the collection."""
        return int(self.collection.count())
