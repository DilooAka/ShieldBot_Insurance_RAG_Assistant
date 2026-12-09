"""Read and validate the assignment's evaluation CSV."""

from __future__ import annotations

import csv
from pathlib import Path

from .models import EvaluationCase, normalise_source_name

REQUIRED_COLUMNS = {
    "id",
    "question",
    "expected_answer",
    "source_documents",
    "test_type",
}
EXPECTED_CASE_IDS = tuple(f"Q{number:02d}" for number in range(1, 21))


class EvaluationDatasetError(ValueError):
    """Raised when the evaluation CSV does not match the assignment schema."""


def load_evaluation_cases(
    path: str | Path,
    *,
    require_all_twenty: bool = True,
) -> list[EvaluationCase]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(
            f"Evaluation CSV not found: {source}. Copy shieldbot_evaluation_set.csv "
            "to data/evaluation/ or pass --dataset with its location."
        )

    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing_columns = sorted(REQUIRED_COLUMNS - columns)
        if missing_columns:
            raise EvaluationDatasetError(
                "Evaluation CSV is missing required columns: " + ", ".join(missing_columns)
            )

        cases: list[EvaluationCase] = []
        seen: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            case_id = (row.get("id") or "").strip().upper()
            question = (row.get("question") or "").strip()
            expected_answer = (row.get("expected_answer") or "").strip()
            source_raw = (row.get("source_documents") or "").strip()
            test_type = (row.get("test_type") or "").strip()

            if not case_id:
                raise EvaluationDatasetError(f"Row {row_number} has no case id.")
            if case_id in seen:
                raise EvaluationDatasetError(f"Duplicate case id: {case_id}")
            if not question or not expected_answer:
                raise EvaluationDatasetError(
                    f"Row {row_number} ({case_id}) must include question and expected_answer."
                )
            seen.add(case_id)

            null_source_values = {"", "nan", "none", "null", "na", "n/a"}
            parts = [
                part.strip()
                for part in source_raw.split(";")
                if part.strip() and part.strip().casefold() not in null_source_values
            ]
            source_is_internal = any("internal" in part.casefold() for part in parts)
            source_is_internal = source_is_internal or "internal data" in test_type.casefold()
            expected_sources = tuple(
                dict.fromkeys(
                    name
                    for name in (normalise_source_name(part) for part in parts)
                    if name
                )
            )

            cases.append(
                EvaluationCase(
                    case_id=case_id,
                    question=question,
                    expected_answer=expected_answer,
                    source_documents_raw=source_raw,
                    expected_source_documents=expected_sources,
                    test_type=test_type,
                    source_is_internal=source_is_internal,
                )
            )

    if not cases:
        raise EvaluationDatasetError("The evaluation CSV contains no test cases.")
    if require_all_twenty:
        missing = [case_id for case_id in EXPECTED_CASE_IDS if case_id not in seen]
        unexpected = [case_id for case_id in seen if case_id not in EXPECTED_CASE_IDS]
        if missing or unexpected or len(cases) != 20:
            parts: list[str] = []
            if missing:
                parts.append("missing: " + ", ".join(missing))
            if unexpected:
                parts.append("unexpected: " + ", ".join(sorted(unexpected)))
            if len(cases) != 20:
                parts.append(f"found {len(cases)} rows; expected 20")
            raise EvaluationDatasetError("Evaluation set must contain Q01–Q20 (20 rows): " + "; ".join(parts))

        order = {case_id: index for index, case_id in enumerate(EXPECTED_CASE_IDS)}
        cases.sort(key=lambda item: order[item.case_id])

    return cases
