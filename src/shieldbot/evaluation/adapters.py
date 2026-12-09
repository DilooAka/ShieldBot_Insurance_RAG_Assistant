"""Small adapters that expose retrieval diagnostics without changing Modules 04–07."""

from __future__ import annotations

from typing import Any

from shieldbot.conversation.models import QueryRewriteResult
from shieldbot.retrieval.hybrid_search import CUSTOMER_CHROMA_FILTER


class RecordingRetrievalPipeline:
    """Transparent wrapper that retains the detailed retrieval response per query."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[dict[str, Any]] = []

    def search_detailed(self, query: str, **kwargs: Any) -> dict[str, Any]:
        # Ask the inner pipeline to rank the complete candidate pool. The answer
        # service still receives only the requested top_k chunks, while the full
        # ranked list is retained for the assignment's MRR calculation.
        requested_top_k = int(kwargs.get("top_k", 5))
        candidate_k = int(kwargs.get("candidate_k", 15))
        expanded_kwargs = dict(kwargs)
        expanded_kwargs["top_k"] = max(requested_top_k, candidate_k)
        response = dict(self.inner.search_detailed(query, **expanded_kwargs))
        full_ranked = response.get("full_ranked_results")
        if not isinstance(full_ranked, list):
            full_ranked = response.get("reranked_results", [])
        response["full_ranked_results"] = full_ranked
        response["reranked_results"] = full_ranked[:requested_top_k]
        response["final_top_k"] = requested_top_k
        self.calls.append({"query": query, "response": response})
        return response

    def response_for(self, query: str | None) -> dict[str, Any] | None:
        if not query:
            return None
        target = query.strip()
        for item in reversed(self.calls):
            if item["query"].strip() == target:
                return item["response"]
        return None

    def clear(self) -> None:
        self.calls.clear()


class BasicVectorOnlyPipeline:
    """A simple semantic-vector baseline: top-k Chroma results, no BM25 or reranking."""

    def __init__(self, *, embedding_generator: Any, vector_store: Any) -> None:
        self.embedding_generator = embedding_generator
        self.vector_store = vector_store

    def search_detailed(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = 60,
        batch_size: int | None = None,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        vector_results = self.vector_store.query(
            self.embedding_generator.embed_query(query),
            top_k=top_k,
            where=CUSTOMER_CHROMA_FILTER,
        )
        ranked = []
        for rank, item in enumerate(vector_results, start=1):
            ranked.append(
                {
                    **item,
                    "rerank_rank": rank,
                    "rerank_score": None,
                    "retrieval_stage": "vector_only_baseline",
                }
            )
        return {
            "query": query,
            "vector_results": vector_results,
            "keyword_results": [],
            "candidate_results": vector_results,
            "reranked_results": ranked,
            "candidate_k": top_k,
            "final_top_k": top_k,
            "rrf_k": None,
            "reranker_model": None,
        }


class PassthroughQueryRewriter:
    """Baseline query handling: use the customer's question as-is, without memory."""

    def rewrite(self, question: str, history: list[Any]) -> QueryRewriteResult:
        clean = question.strip()
        return QueryRewriteResult(
            original_question=clean,
            standalone_query=clean,
            is_follow_up=False,
            needs_clarification=False,
            clarification_question=None,
            rewrite_source="passthrough",
            model_name=None,
        )
