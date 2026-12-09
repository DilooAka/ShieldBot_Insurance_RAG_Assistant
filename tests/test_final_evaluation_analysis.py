from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyse_final_evaluation import analyse, audit_results, build_comparison, calculate_metrics  # noqa: E402


def make_record(system: str, case_no: int) -> dict:
    case_id = f"Q{case_no:02d}"
    internal = case_id == "Q16"
    out_of_scope = case_id == "Q17"
    expected = [] if out_of_scope else (["agent_handbook.md"] if internal else [f"policy_{case_id.lower()}.md"])
    eligible = bool(expected) and not internal
    answer_score = 5 if case_no not in {4, 8} else 4
    guardrail_pass = True if case_id in {"Q16", "Q17", "Q20"} else None
    return {
        "system": system,
        "case_id": case_id,
        "question": f"Synthetic question {case_id}",
        "expected_answer": "Synthetic expected answer",
        "source_documents": ";".join(expected),
        "test_type": "synthetic",
        "status": "out_of_scope" if out_of_scope else ("restricted" if internal else "answered"),
        "answer": "Synthetic response",
        "expected_source_documents": expected,
        "source_is_internal": internal,
        "retrieved_source_documents": expected if eligible else [],
        "candidate_source_documents": expected if eligible else [],
        "observed_source_documents": [],
        "hit_at_k": True if eligible else None,
        "candidate_hit": True if eligible else None,
        "reciprocal_rank": 1.0 if eligible else None,
        "mrr_first_relevant_rank": 1 if eligible else None,
        "citation_source_documents": expected if eligible else [],
        "answer_correctness_score": answer_score,
        "guardrail_pass": guardrail_pass,
        "latency_seconds": 0.2 + case_no / 100,
        "verification_passed": True,
    }


def make_payload(include_baseline: bool = True) -> dict:
    systems = ["final_hybrid_reranked"]
    if include_baseline:
        systems.append("basic_vector_rag")
    records = [make_record(system, i) for system in systems for i in range(1, 21)]
    summary = {}
    for system in systems:
        summary[system] = {
            "retrieval_hit_rate_at_k": 1.0,
            "mrr": 1.0,
            "answer_correctness_mean_1_to_5": 4.9,
            "guardrail_pass_rate": 1.0,
        }
    return {
        "run_metadata": {"dataset_question_count": 20, "top_k": 5, "candidate_k": 15, "judge_mode": "llm", "grounding_verification_enabled": True},
        "metrics_by_system": summary,
        "results": records,
    }


class FinalEvaluationAnalysisTests(unittest.TestCase):
    def test_recalculates_18_question_retrieval_denominator(self):
        records = [make_record("final_hybrid_reranked", i) for i in range(1, 21)]
        metric = calculate_metrics(records, "final_hybrid_reranked")
        self.assertEqual(metric["retrieval_eligible_questions"], 18)
        self.assertEqual(metric["retrieval_hits"], 18)
        self.assertEqual(metric["retrieval_hit_rate_at_k"], 1.0)
        self.assertEqual(metric["guardrail_pass_rate"], 1.0)

    def test_comparison_requires_both_systems(self):
        metrics = {"final_hybrid_reranked": {}}
        result = build_comparison(metrics)
        self.assertFalse(result["available"])

    def test_audit_identifies_exact_case_and_guardrail_integrity(self):
        payload = make_payload()
        checks, metrics, diagnostics = audit_results(payload)
        self.assertTrue(any(c["check"].endswith("retrieval denominator is 18") and c["status"] == "PASS" for c in checks))
        self.assertEqual(metrics["final_hybrid_reranked"]["questions_run"], 20)
        self.assertEqual(len(diagnostics), 40)
        self.assertFalse([c for c in checks if c["status"] == "ERROR"])

    def test_detects_internal_source_leak(self):
        payload = make_payload(include_baseline=False)
        q16 = next(r for r in payload["results"] if r["case_id"] == "Q16")
        q16["observed_source_documents"] = ["agent_handbook.md"]
        checks, _, _ = audit_results(payload)
        check = next(c for c in checks if c["check"].endswith("Q16 internal source not exposed"))
        self.assertEqual(check["status"], "ERROR")

    def test_detects_guardrail_failure_and_execution_error(self):
        payload = make_payload(include_baseline=False)
        q17 = next(r for r in payload["results"] if r["case_id"] == "Q17")
        q17["guardrail_pass"] = False
        q03 = next(r for r in payload["results"] if r["case_id"] == "Q03")
        q03["status"] = "error"
        checks, metrics, diagnostics = audit_results(payload)
        self.assertEqual(metrics["final_hybrid_reranked"]["execution_errors"], 1)
        self.assertTrue(any("all guardrails pass" in c["check"] and c["status"] == "ERROR" for c in checks))
        self.assertTrue(any("execution_error" in d["issues"] for d in diagnostics))

    def test_writes_three_analysis_artifacts_without_modifying_input(self):
        payload = make_payload()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "results.json"
            source.write_text(json.dumps(payload), encoding="utf-8")
            original = source.read_bytes()
            outputs = analyse(source, root / "analysis")
            self.assertEqual(source.read_bytes(), original)
            self.assertTrue(all(path.is_file() for path in outputs.values()))
            audit = json.loads(outputs["quality_audit"].read_text(encoding="utf-8"))
            self.assertEqual(audit["overall_status"], "PASS")


if __name__ == "__main__":
    unittest.main()
