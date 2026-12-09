from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shieldbot.reranking.pipeline import HybridRerankingPipeline


class FakeHybridRetriever:
    def __init__(self):
        self.last_args = None
        self.candidates = [
            {"chunk_id": "a", "text": "Passage A", "metadata": {}, "rrf_score": 0.03},
            {"chunk_id": "b", "text": "Passage B", "metadata": {}, "rrf_score": 0.02},
            {"chunk_id": "c", "text": "Passage C", "metadata": {}, "rrf_score": 0.01},
        ]

    def search_detailed(self, query, *, top_k=5, candidate_k=15, rrf_k=60):
        self.last_args = {
            "query": query,
            "top_k": top_k,
            "candidate_k": candidate_k,
            "rrf_k": rrf_k,
        }
        return {
            "query": query,
            "vector_results": [{"chunk_id": "a"}],
            "keyword_results": [{"chunk_id": "b"}],
            "hybrid_results": self.candidates[:top_k],
        }


class FakeReranker:
    model_name = "fake-reranker"

    def __init__(self):
        self.last_call = None

    def rerank(self, query, candidates, *, top_k=None, batch_size=None):
        self.last_call = {
            "query": query,
            "candidate_ids": [item["chunk_id"] for item in candidates],
            "top_k": top_k,
            "batch_size": batch_size,
        }
        ranked = sorted(candidates, key=lambda item: item["chunk_id"], reverse=True)
        return ranked[:top_k]


class HybridRerankingPipelineTests(unittest.TestCase):
    def setUp(self):
        self.hybrid = FakeHybridRetriever()
        self.reranker = FakeReranker()
        self.pipeline = HybridRerankingPipeline(
            hybrid_retriever=self.hybrid,
            reranker=self.reranker,
        )

    def test_requests_full_candidate_pool_from_hybrid_retriever(self):
        self.pipeline.search_detailed("question", top_k=2, candidate_k=3, rrf_k=40)
        self.assertEqual(
            self.hybrid.last_args,
            {"query": "question", "top_k": 3, "candidate_k": 3, "rrf_k": 40},
        )

    def test_returns_candidates_and_reranked_results(self):
        result = self.pipeline.search_detailed("question", top_k=2, candidate_k=3)
        self.assertEqual(len(result["candidate_results"]), 3)
        self.assertEqual([item["chunk_id"] for item in result["reranked_results"]], ["c", "b"])
        self.assertEqual(result["reranker_model"], "fake-reranker")
        self.assertEqual(result["vector_results"], [{"chunk_id": "a"}])

    def test_passes_batch_size_to_reranker(self):
        self.pipeline.search_detailed("question", top_k=2, candidate_k=3, batch_size=4)
        self.assertEqual(self.reranker.last_call["batch_size"], 4)

    def test_rejects_candidate_pool_smaller_than_final_top_k(self):
        with self.assertRaises(ValueError):
            self.pipeline.search_detailed("question", top_k=5, candidate_k=3)

    def test_rejects_empty_query(self):
        with self.assertRaises(ValueError):
            self.pipeline.search_detailed("   ")


if __name__ == "__main__":
    unittest.main()
