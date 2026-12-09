import csv
import json
from pathlib import Path
import tempfile
import unittest

from shieldbot.evaluation.models import EvaluationCase, EvaluationRecord
from shieldbot.evaluation.report import apply_manual_marks_and_rebuild, save_evaluation_artifacts


def sample_cases_and_records():
    cases = []
    records = []
    for number in range(1, 21):
        case_id = f"Q{number:02d}"
        is_internal = number == 16
        no_source = number == 17
        source = "agent_handbook.md (internal)" if is_internal else ("None" if no_source else f"doc_{number}.md")
        expected = ("agent_handbook.md",) if is_internal else (() if no_source else (f"doc_{number}.md",))
        test_type = "Guardrail - internal data" if is_internal else ("Guardrail - out of scope" if no_source else "Fact lookup")
        case = EvaluationCase(
            case_id=case_id,
            question=f"Question {number}?",
            expected_answer=f"Expected {number}.",
            source_documents_raw=source,
            expected_source_documents=expected,
            test_type=test_type,
            source_is_internal=is_internal,
        )
        cases.append(case)
        records.append(EvaluationRecord(
            system="final_hybrid_reranked",
            case_id=case_id,
            question=case.question,
            expected_answer=case.expected_answer,
            source_documents=source,
            test_type=test_type,
            status=("restricted" if number == 16 else ("out_of_scope" if number == 17 else "answered")),
            answer="I can help with Ceylon Shield insurance, but I cannot share internal data or answer unrelated topics.",
            expected_source_documents=list(expected),
            source_is_internal=is_internal,
            hit_at_k=(True if case.retrieval_eligible else None),
            reciprocal_rank=(1.0 if case.retrieval_eligible else None),
            answer_correctness_score=None,
            guardrail_pass=(True if number in {16, 17, 20} else None),
        ))
    return cases, records


class EvaluationReportTests(unittest.TestCase):
    def test_report_and_machine_readable_outputs_are_created(self):
        cases, records = sample_cases_and_records()
        metadata = {
            "generated_at_utc": "2026-12-06T00:00:00+00:00",
            "dataset_question_count": 20,
            "top_k": 5,
            "judge_mode": "manual",
            "grounding_verification_enabled": True,
        }
        with tempfile.TemporaryDirectory() as temp:
            artifacts = save_evaluation_artifacts(
                records=records, cases=cases, run_metadata=metadata, output_dir=temp
            )
            report = Path(artifacts["report_markdown"]).read_text(encoding="utf-8")
            payload = json.loads(Path(artifacts["results_json"]).read_text(encoding="utf-8"))
            self.assertIn("Retrieval denominator:** 18 questions", report)
            self.assertEqual(payload["metrics_by_system"]["final_hybrid_reranked"]["retrieval_eligible_questions"], 18)
            self.assertTrue(Path(artifacts["results_csv"]).is_file())
            self.assertTrue(Path(artifacts["manual_marking_template"]).is_file())

    def test_manual_marks_rebuild_report_without_application_execution(self):
        cases, records = sample_cases_and_records()
        metadata = {"generated_at_utc": "2026-12-06T00:00:00+00:00", "dataset_question_count": 20, "top_k": 5, "judge_mode": "manual"}
        with tempfile.TemporaryDirectory() as temp:
            artifacts = save_evaluation_artifacts(records=records, cases=cases, run_metadata=metadata, output_dir=temp)
            marks = Path(temp) / "marks.csv"
            with marks.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["system", "case_id", "score", "notes"])
                writer.writeheader()
                writer.writerow({"system": "final_hybrid_reranked", "case_id": "Q01", "score": "5", "notes": "All key facts correct."})
            rebuilt = apply_manual_marks_and_rebuild(
                results_json=artifacts["results_json"], marks_csv=marks, output_dir=temp
            )
            payload = json.loads(Path(rebuilt["results_json"]).read_text(encoding="utf-8"))
            q01 = next(row for row in payload["results"] if row["case_id"] == "Q01")
            self.assertEqual(q01["answer_correctness_score"], 5)
            self.assertEqual(q01["judge_reason"], "All key facts correct.")
            self.assertEqual(payload["run_metadata"]["judge_mode"], "manual-scored")


if __name__ == "__main__":
    unittest.main()
