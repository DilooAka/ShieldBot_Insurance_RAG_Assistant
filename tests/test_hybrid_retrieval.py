"""Unit tests for BM25 filtering and Reciprocal Rank Fusion."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shieldbot.retrieval.hybrid_search import HybridRetriever, reciprocal_rank_fusion
from shieldbot.retrieval.keyword_search import KeywordSearchIndex, tokenize


class FakeEmbeddingGenerator:
    def embed_query(self, query: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class FakeVectorStore:
    def __init__(self, results):
        self.results = results
        self.last_where = None

    def query(self, query_embedding, *, top_k=5, where=None):
        self.last_where = where
        return self.results[:top_k]


class FakeKeywordIndex:
    def __init__(self, results):
        self.results = results
        self.last_customer_only = None

    def search(self, query, *, top_k=10, customer_only=True):
        self.last_customer_only = customer_only
        return self.results[:top_k]


def record(chunk_id, text, *, status="active", audience="public"):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": {
            "doc_id": chunk_id,
            "title": "Test insurance document",
            "status": status,
            "audience": audience,
        },
    }


class TokenizationTests(unittest.TestCase):
    def test_tokenize_is_case_insensitive_and_splits_punctuation(self):
        self.assertEqual(
            tokenize("PRE-EXISTING LKR 8,000,000"),
            ["pre", "existing", "lkr", "8", "000", "000"],
        )

    def test_tokenize_keeps_negation_words(self):
        self.assertIn("not", tokenize("This policy is NOT covered"))


class KeywordIndexTests(unittest.TestCase):
    def test_bm25_finds_exact_terms(self):
        records = [
            record("motor", "Motor comprehensive policy young driver excess LKR 30000"),
            record("health", "Health policy maternity benefits waiting period"),
        ]
        index = KeywordSearchIndex(records)
        results = index.search("young driver excess LKR 30000", top_k=2)
        self.assertTrue(results)
        self.assertEqual(results[0]["chunk_id"], "motor")

    def test_customer_search_excludes_internal_and_superseded(self):
        records = [
            record("public", "Life policy information agent commission"),
            record("internal", "Life policy information agent commission", audience="internal"),
            record("old", "Life policy information agent commission", status="superseded"),
        ]
        index = KeywordSearchIndex(records)
        results = index.search("life policy agent commission", top_k=10)
        self.assertEqual([item["chunk_id"] for item in results], ["public"])

    def test_no_matching_terms_returns_empty_list(self):
        index = KeywordSearchIndex([record("a", "Motor insurance excess")])
        self.assertEqual(index.search("zebra astrophysics", top_k=5), [])


class FusionTests(unittest.TestCase):
    def test_rrf_deduplicates_and_rewards_presence_in_both_lists(self):
        vector = [
            {"chunk_id": "a", "text": "A", "distance": 0.1, "metadata": {}},
            {"chunk_id": "b", "text": "B", "distance": 0.2, "metadata": {}},
        ]
        bm25 = [
            {"chunk_id": "b", "text": "B", "bm25_score": 4.0, "metadata": {}},
            {"chunk_id": "c", "text": "C", "bm25_score": 3.0, "metadata": {}},
        ]
        fused = reciprocal_rank_fusion([vector, bm25], rrf_k=60)
        self.assertEqual(len(fused), 3)
        self.assertEqual(fused[0]["chunk_id"], "b")
        self.assertEqual(set(fused[0]["retrieval_sources"]), {"vector", "bm25"})

    def test_rrf_rejects_missing_chunk_id(self):
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([[{"text": "missing ID"}]])

    def test_hybrid_search_uses_customer_filters_on_both_channels(self):
        vector_results = [
            {
                "chunk_id": "a", "text": "A", "distance": 0.1,
                "metadata": {"status": "active", "audience": "public"},
            }
        ]
        keyword_results = [
            {
                "chunk_id": "a", "text": "A", "bm25_score": 2.0,
                "metadata": {"status": "active", "audience": "public"},
            }
        ]
        vector = FakeVectorStore(vector_results)
        keyword = FakeKeywordIndex(keyword_results)
        retriever = HybridRetriever(
            embedding_generator=FakeEmbeddingGenerator(),
            vector_store=vector,
            keyword_index=keyword,
        )
        results = retriever.search("test query", top_k=3, candidate_k=5)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["chunk_id"], "a")
        self.assertIsNotNone(vector.last_where)
        self.assertTrue(keyword.last_customer_only)


if __name__ == "__main__":
    unittest.main()
