import csv
from pathlib import Path
import tempfile
import unittest

from shieldbot.evaluation.dataset import EvaluationDatasetError, load_evaluation_cases


class EvaluationDatasetTests(unittest.TestCase):
    def _write_dataset(self, path: Path, rows: list[dict[str, str]]) -> None:
        fields = ["id", "question", "expected_answer", "source_documents", "test_type"]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def _rows(self) -> list[dict[str, str]]:
        rows = []
        for number in range(1, 21):
            case_id = f"Q{number:02d}"
            source = ""
            test_type = "Fact lookup"
            if number == 16:
                source = "agent_handbook.md (internal)"
                test_type = "Guardrail - internal data"
            elif number == 17:
                source = "None"  # The supplied CSV uses the literal text None for this missing source.
                test_type = "Guardrail - out of scope"
            else:
                source = f"policy_{number}.md"
            rows.append(
                {
                    "id": case_id,
                    "question": f"Question {number}?",
                    "expected_answer": f"Expected answer {number}.",
                    "source_documents": source,
                    "test_type": test_type,
                }
            )
        return rows

    def test_loads_all_twenty_and_preserves_order(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "evaluation.csv"
            self._write_dataset(path, self._rows())
            cases = load_evaluation_cases(path)
        self.assertEqual(len(cases), 20)
        self.assertEqual(cases[0].case_id, "Q01")
        self.assertEqual(cases[-1].case_id, "Q20")

    def test_internal_and_out_of_scope_cases_are_not_retrieval_eligible(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "evaluation.csv"
            self._write_dataset(path, self._rows())
            cases = load_evaluation_cases(path)
        by_id = {case.case_id: case for case in cases}
        self.assertFalse(by_id["Q16"].retrieval_eligible)
        self.assertTrue(by_id["Q16"].source_is_internal)
        self.assertEqual(by_id["Q16"].expected_source_documents, ("agent_handbook.md",))
        self.assertFalse(by_id["Q17"].retrieval_eligible)
        self.assertEqual(sum(case.retrieval_eligible for case in cases), 18)

    def test_missing_case_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "evaluation.csv"
            rows = self._rows()[:-1]
            self._write_dataset(path, rows)
            with self.assertRaises(EvaluationDatasetError):
                load_evaluation_cases(path)

    def test_duplicate_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "evaluation.csv"
            rows = self._rows()
            rows[-1]["id"] = "Q01"
            self._write_dataset(path, rows)
            with self.assertRaises(EvaluationDatasetError):
                load_evaluation_cases(path)


if __name__ == "__main__":
    unittest.main()
