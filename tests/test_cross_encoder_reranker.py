from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shieldbot.reranking.cross_encoder_reranker import CrossEncoderReranker


class FakeCrossEncoder:
    def __init__(self, scores):
        self.scores = scores
        self.last_pairs = None
        self.last_batch_size = None
        self.call_count = 0

    def predict(self, sentences, *, batch_size=32, show_progress_bar=None):
        self.last_pairs = list(sentences)
        self.last_batch_size = batch_size
        self.call_count += 1
        return self.scores


def candidate(chunk_id, text):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": {"source_path": f"{chunk_id}.md", "status": "active", "audience": "public"},
        "rrf_score": 0.02,
        "retrieval_sources": ["vector", "bm25"],
    }


class CrossEncoderRerankerTests(unittest.TestCase):
    def test_reranks_by_descending_score(self):
        model = FakeCrossEncoder([0.2, 2.5, -0.3])
        reranker = CrossEncoderReranker(model=model)
        results = reranker.rerank(
            "What is the waiting period?",
            [candidate("a", "Passage A"), candidate("b", "Passage B"), candidate("c", "Passage C")],
        )
        self.assertEqual([item["chunk_id"] for item in results], ["b", "a", "c"])
        self.assertEqual([item["rerank_rank"] for item in results], [1, 2, 3])

    def test_preserves_existing_retrieval_fields(self):
        model = FakeCrossEncoder([1.2])
        original = candidate("chunk-1", "Relevant policy passage")
        result = CrossEncoderReranker(model=model).rerank("policy question", [original])[0]
        self.assertEqual(result["rrf_score"], 0.02)
        self.assertEqual(result["retrieval_sources"], ["vector", "bm25"])
        self.assertEqual(result["metadata"]["source_path"], "chunk-1.md")
        self.assertEqual(result["reranker_model"], "cross-encoder/ms-marco-MiniLM-L6-v2")

    def test_constructs_query_passage_pairs(self):
        model = FakeCrossEncoder([0.5])
        CrossEncoderReranker(model=model).rerank("Customer query", [candidate("a", "Policy text")])
        self.assertEqual(model.last_pairs, [("Customer query", "Policy text")])

    def test_applies_top_k(self):
        model = FakeCrossEncoder([0.1, 0.9, 0.5])
        results = CrossEncoderReranker(model=model).rerank(
            "query",
            [candidate("a", "A"), candidate("b", "B"), candidate("c", "C")],
            top_k=2,
        )
        self.assertEqual([item["chunk_id"] for item in results], ["b", "c"])

    def test_tied_scores_preserve_original_order(self):
        model = FakeCrossEncoder([0.7, 0.7, 0.7])
        results = CrossEncoderReranker(model=model).rerank(
            "query", [candidate("a", "A"), candidate("b", "B"), candidate("c", "C")]
        )
        self.assertEqual([item["chunk_id"] for item in results], ["a", "b", "c"])

    def test_empty_candidate_list_does_not_call_model(self):
        model = FakeCrossEncoder([])
        results = CrossEncoderReranker(model=model).rerank("query", [])
        self.assertEqual(results, [])
        self.assertEqual(model.call_count, 0)

    def test_rejects_empty_query(self):
        reranker = CrossEncoderReranker(model=FakeCrossEncoder([0.1]))
        with self.assertRaises(ValueError):
            reranker.rerank("   ", [candidate("a", "A")])

    def test_rejects_candidate_without_text(self):
        reranker = CrossEncoderReranker(model=FakeCrossEncoder([0.1]))
        with self.assertRaises(ValueError):
            reranker.rerank("query", [{"chunk_id": "a", "text": " "}])

    def test_rejects_score_count_mismatch(self):
        reranker = CrossEncoderReranker(model=FakeCrossEncoder([0.1]))
        with self.assertRaises(ValueError):
            reranker.rerank("query", [candidate("a", "A"), candidate("b", "B")])

    def test_uses_requested_batch_size(self):
        model = FakeCrossEncoder([0.1])
        reranker = CrossEncoderReranker(model=model, batch_size=8)
        reranker.rerank("query", [candidate("a", "A")], batch_size=3)
        self.assertEqual(model.last_batch_size, 3)


if __name__ == "__main__":
    unittest.main()
