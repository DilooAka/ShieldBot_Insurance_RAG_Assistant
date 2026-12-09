"""Compose the existing hybrid retriever with a CrossEncoder reranker."""

from __future__ import annotations

from typing import Any, Protocol


class _HybridRetriever(Protocol):
    def search_detailed(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = 60,
    ) -> dict[str, Any]: ...


class _Reranker(Protocol):
    model_name: str

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        top_k: int | None = None,
        batch_size: int | None = None,
    ) -> list[dict[str, Any]]: ...


class HybridRerankingPipeline:
    """Retrieve candidates with the Module 04 pipeline, then rerank them.

    The reranker cannot recover a relevant chunk that was not retrieved into
    the candidate pool. candidate_k should therefore be tuned using evaluation.
    """

    def __init__(
        self,
        *,
        hybrid_retriever: _HybridRetriever,
        reranker: _Reranker,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker

    def search_detailed(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = 60,
        batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Return both pre-rerank candidates and final reranked evidence."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero.")
        if candidate_k < top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k.")
        if rrf_k < 0:
            raise ValueError("rrf_k cannot be negative.")
        if batch_size is not None and batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        # Ask Module 04 for the full candidate pool, rather than its usual
        # final display size. The CrossEncoder will select the final top_k.
        hybrid_response = self.hybrid_retriever.search_detailed(
            query,
            top_k=candidate_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
        )
        candidates = list(hybrid_response.get("hybrid_results", []))
        reranked_results = self.reranker.rerank(
            query,
            candidates,
            top_k=top_k,
            batch_size=batch_size,
        )

        return {
            "query": query,
            "vector_results": hybrid_response.get("vector_results", []),
            "keyword_results": hybrid_response.get("keyword_results", []),
            "candidate_results": candidates,
            "reranked_results": reranked_results,
            "candidate_k": candidate_k,
            "final_top_k": top_k,
            "rrf_k": rrf_k,
            "reranker_model": self.reranker.model_name,
        }

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = 60,
        batch_size: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return only final reranked results."""
        return self.search_detailed(
            query,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            batch_size=batch_size,
        )["reranked_results"]
