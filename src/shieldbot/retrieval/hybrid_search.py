"""Hybrid retrieval: Chroma vector search + BM25 + Reciprocal Rank Fusion."""

from __future__ import annotations

from typing import Any, Protocol


CUSTOMER_CHROMA_FILTER: dict[str, Any] = {
    "$and": [
        {"status": "active"},
        {"audience": "public"},
    ]
}


class _EmbeddingGenerator(Protocol):
    def embed_query(self, query: str) -> list[float]: ...


class _VectorStore(Protocol):
    def query(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]: ...


class _KeywordIndex(Protocol):
    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        customer_only: bool = True,
    ) -> list[dict[str, Any]]: ...


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    *,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Fuse ranked result lists using RRF, deduplicating by chunk_id.

    For each list, a result at rank r (1-based) contributes 1/(rrf_k + r).
    Raw BM25 scores and Chroma distances are deliberately not added together:
    they are different scales and should not be treated as directly comparable.
    """
    if rrf_k < 0:
        raise ValueError("rrf_k cannot be negative.")

    fused: dict[str, dict[str, Any]] = {}

    for source_list in ranked_lists:
        for rank, result in enumerate(source_list, start=1):
            chunk_id = str(result.get("chunk_id", "")).strip()
            if not chunk_id:
                raise ValueError("Every retrieval result must have a chunk_id.")

            if chunk_id not in fused:
                fused[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": result.get("text", ""),
                    "metadata": dict(result.get("metadata") or {}),
                    "rrf_score": 0.0,
                    "retrieval_sources": [],
                    "vector_distance": None,
                    "bm25_score": None,
                }

            item = fused[chunk_id]
            item["rrf_score"] += 1.0 / (rrf_k + rank)

            # Keep useful evidence from both channels when a chunk appears twice.
            if result.get("text") and not item.get("text"):
                item["text"] = result["text"]
            if result.get("metadata") and not item.get("metadata"):
                item["metadata"] = dict(result["metadata"])

            source = result.get("retrieval_source")
            if source is None:
                if "distance" in result:
                    source = "vector"
                elif "bm25_score" in result:
                    source = "bm25"
                else:
                    source = "unknown"
            if source not in item["retrieval_sources"]:
                item["retrieval_sources"].append(source)

            if "distance" in result and result["distance"] is not None:
                item["vector_distance"] = float(result["distance"])
            if "bm25_score" in result and result["bm25_score"] is not None:
                item["bm25_score"] = float(result["bm25_score"])

    return sorted(
        fused.values(),
        key=lambda row: (-row["rrf_score"], row["chunk_id"]),
    )


class HybridRetriever:
    """Combine semantic vector retrieval and lexical BM25 retrieval."""

    def __init__(
        self,
        *,
        embedding_generator: _EmbeddingGenerator,
        vector_store: _VectorStore,
        keyword_index: _KeywordIndex,
    ) -> None:
        self.embedding_generator = embedding_generator
        self.vector_store = vector_store
        self.keyword_index = keyword_index

    def search_detailed(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = 60,
    ) -> dict[str, Any]:
        """Return raw channel results and the fused RRF ranking."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero.")

        query_vector = self.embedding_generator.embed_query(query)
        vector_results = self.vector_store.query(
            query_vector,
            top_k=candidate_k,
            where=CUSTOMER_CHROMA_FILTER,
        )
        keyword_results = self.keyword_index.search(
            query,
            top_k=candidate_k,
            customer_only=True,
        )

        vector_for_fusion = [
            {**result, "retrieval_source": "vector"}
            for result in vector_results
        ]
        keyword_for_fusion = [
            {**result, "retrieval_source": "bm25"}
            for result in keyword_results
        ]
        fused = reciprocal_rank_fusion(
            [vector_for_fusion, keyword_for_fusion],
            rrf_k=rrf_k,
        )

        return {
            "query": query,
            "vector_results": vector_results,
            "keyword_results": keyword_results,
            "hybrid_results": fused[:top_k],
            "candidate_k": candidate_k,
            "rrf_k": rrf_k,
        }

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """Return only the fused top-k results for application use."""
        return self.search_detailed(
            query,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
        )["hybrid_results"]
