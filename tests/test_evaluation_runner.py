from types import SimpleNamespace
import unittest

from shieldbot.evaluation.models import EvaluationCase
from shieldbot.evaluation.runner import _all_capture_source_names, _diagnostic_error, run_one_case


class FakeCapture:
    def __init__(self, response):
        self.response = response
        self.cleared = False

    def clear(self):
        self.cleared = True

    def response_for(self, query):
        return self.response if query == "standalone question" else None


class FakeAssistant:
    def ask(self, session_id, question, **kwargs):
        return SimpleNamespace(
            status="answered",
            answer="Grounded answer.",
            standalone_query="standalone question",
            sources=(SimpleNamespace(source_file="folder/policy.md"),),
            verification_passed=True,
            handoff_recommended=False,
            model_name="fake-model",
            diagnostics={},
        )


class EvaluationRunnerTests(unittest.TestCase):
    def test_all_retrieval_calls_are_included_for_internal_source_audit(self):
        capture = SimpleNamespace(calls=[
            {"query": "customer contact lookup", "response": {
                "vector_results": [{"metadata": {"source_file": "internal/agent_handbook.md"}}],
                "candidate_results": [{"metadata": {"source_file": "customer_service.md"}}],
                "full_ranked_results": [{"metadata": {"source_file": "archive/agent_handbook.md"}}],
            }}
        ])
        self.assertEqual(_all_capture_source_names(capture), ["agent_handbook.md", "customer_service.md"])

    def test_non_error_unknown_diagnostics_are_not_execution_errors(self):
        response = SimpleNamespace(status="unknown", diagnostics={"stage": "evidence_preparation"})
        self.assertIsNone(_diagnostic_error(response))

    def test_error_status_preserves_safe_diagnostic_classification(self):
        response = SimpleNamespace(status="error", diagnostics={"stage": "retrieval", "error_type": "TimeoutError"})
        self.assertEqual(_diagnostic_error(response), "stage=retrieval; error_type=TimeoutError")

    def test_run_one_case_records_retrieval_citations_and_answer(self):
        case = EvaluationCase(
            case_id="Q01", question="Question?", expected_answer="Expected answer.",
            source_documents_raw="policy.md", expected_source_documents=("policy.md",),
            test_type="Fact lookup",
        )
        ranked = [{"chunk_id": "c1", "metadata": {"source_file": "folder/policy.md"}}]
        capture = FakeCapture({"reranked_results": ranked, "candidate_results": ranked})
        record = run_one_case(
            case=case, system="final", assistant=FakeAssistant(), capture=capture,
            provider=SimpleNamespace(model="fake-model"), top_k=5, candidate_k=15,
            rrf_k=60, batch_size=16, judge=None,
        )
        self.assertTrue(capture.cleared)
        self.assertEqual(record.status, "answered")
        self.assertTrue(record.hit_at_k)
        self.assertEqual(record.reciprocal_rank, 1.0)
        self.assertEqual(record.citation_source_documents, ["policy.md"])
        self.assertEqual(record.observed_source_documents, ["policy.md"])
        self.assertEqual(record.retrieved_chunk_ids, ["c1"])
        self.assertEqual(record.answer, "Grounded answer.")


if __name__ == "__main__":
    unittest.main()
