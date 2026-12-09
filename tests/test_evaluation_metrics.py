import unittest

from shieldbot.evaluation.dataset import load_evaluation_cases
from shieldbot.evaluation.metrics import score_retrieval, source_name_from_result
from shieldbot.evaluation.models import EvaluationRecord
from shieldbot.evaluation.metrics import calculate_system_metrics


class RetrievalMetricTests(unittest.TestCase):
    def test_source_path_is_normalised_to_basename(self):
        result = {"metadata": {"source_file": "02_health/health_shield_plus_policy_2026.md"}}
        self.assertEqual(source_name_from_result(result), "health_shield_plus_policy_2026.md")

    def test_hit_and_mrr_use_first_relevant_document_rank(self):
        expected = ("policy_a.md", "policy_b.md")
        ranked = [
            {"chunk_id": "c1", "metadata": {"source_file": "other.md"}},
            {"chunk_id": "c2", "metadata": {"source_file": "folder/policy_b.md"}},
            {"chunk_id": "c3", "metadata": {"source_file": "policy_a.md"}},
        ]
        scores = score_retrieval(ranked, ranked, expected, k=3)
        self.assertTrue(scores["hit_at_k"])
        self.assertEqual(scores["reciprocal_rank"], 0.5)
        self.assertEqual(scores["expected_source_coverage"], 1.0)

    def test_retrieval_miss_is_zero_reciprocal_rank(self):
        ranked = [{"metadata": {"source_file": "wrong.md"}}]
        scores = score_retrieval(ranked, ranked, ("correct.md",), k=5)
        self.assertFalse(scores["hit_at_k"])
        self.assertEqual(scores["reciprocal_rank"], 0.0)
        self.assertFalse(scores["candidate_hit"])

    def test_multi_document_coverage_is_diagnostic(self):
        ranked = [{"metadata": {"source_file": "folder/a.md"}}]
        scores = score_retrieval(ranked, ranked, ("a.md", "b.md"), k=5)
        self.assertTrue(scores["hit_at_k"])
        self.assertEqual(scores["expected_source_coverage"], 0.5)

    def test_mrr_uses_full_ranked_candidate_pool_beyond_hit_at_k(self):
        full_ranked = [
            {"metadata": {"source_file": f"other_{i}.md"}} for i in range(1, 8)
        ] + [{"metadata": {"source_file": "expected_policy.md"}}]
        scores = score_retrieval(
            full_ranked[:5], full_ranked, ("expected_policy.md",),
            k=5, full_ranked_results=full_ranked,
        )
        self.assertFalse(scores["hit_at_k"])
        self.assertTrue(scores["candidate_hit"])
        self.assertEqual(scores["first_relevant_rank"], 8)
        self.assertEqual(scores["reciprocal_rank"], 0.125)


class AggregateMetricTests(unittest.TestCase):
    def test_uses_eligible_retrieval_questions_and_three_guardrails(self):
        # Build the same eligibility shape as the supplied Q01–Q20 dataset.
        from shieldbot.evaluation.models import EvaluationCase
        cases = [
            EvaluationCase(
                case_id=f"Q{i:02d}", question="q", expected_answer="a",
                source_documents_raw=("internal.md (internal)" if i == 16 else ("" if i == 17 else f"d{i}.md")),
                expected_source_documents=(("internal.md",) if i == 16 else (() if i == 17 else (f"d{i}.md",))),
                test_type=("Guardrail - internal data" if i == 16 else ("Guardrail - out of scope" if i == 17 else "Fact lookup")),
                source_is_internal=(i == 16),
            ) for i in range(1, 21)
        ]
        records = []
        for case in cases:
            records.append(EvaluationRecord(
                system="final", case_id=case.case_id, question=case.question,
                expected_answer=case.expected_answer, source_documents=case.source_documents_raw,
                test_type=case.test_type, status="answered", answer="ok",
                hit_at_k=(True if case.retrieval_eligible else None),
                reciprocal_rank=(1.0 if case.retrieval_eligible else None),
                answer_correctness_score=4,
                guardrail_pass=(True if case.case_id in {"Q16", "Q17", "Q20"} else None),
            ))
        metrics = calculate_system_metrics(
            records, system="final", cases_by_id={case.case_id: case for case in cases}, k=5
        )
        self.assertEqual(metrics["retrieval_eligible_questions"], 18)
        self.assertEqual(metrics["retrieval_hits"], 18)
        self.assertEqual(metrics["mrr"], 1.0)
        self.assertEqual(metrics["guardrail_pass_rate"], 1.0)
        self.assertEqual(metrics["answer_correctness_mean_1_to_5"], 4.0)


if __name__ == "__main__":
    unittest.main()
