"""R10 metrics: retrieval hit rate, MRR, answer score and guardrail rate."""

from __future__ import annotations

from collections import Counter
from statistics import mean
from typing import Any, Iterable

from .models import EvaluationCase, EvaluationRecord, normalise_source_name


def source_name_from_result(result: dict[str, Any]) -> str:
    metadata = result.get("metadata") if isinstance(result, dict) else {}
    metadata = metadata if isinstance(metadata, dict) else {}
    candidates = (
        metadata.get("source_file"),
        metadata.get("source_path"),
        metadata.get("filename"),
        metadata.get("file_name"),
        result.get("source_file") if isinstance(result, dict) else None,
    )
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return normalise_source_name(candidate)
    return ""


def source_names_from_results(results: Iterable[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for result in results:
        name = source_name_from_result(result)
        if name and name not in names:
            names.append(name)
    return names


def score_retrieval(
    retrieved: list[dict[str, Any]],
    candidate_results: list[dict[str, Any]],
    expected_sources: tuple[str, ...],
    *,
    k: int,
    full_ranked_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score top-k retrieval hit rate and MRR over the full ranked candidate list.

    A query with multiple expected source documents is considered a hit when
    any one of those relevant documents appears. Hit@k uses the final top-k;
    MRR uses the first relevant document in ``full_ranked_results`` (normally
    the complete CrossEncoder-ranked candidate pool up to candidate_k).
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    if not expected_sources:
        return {
            "hit_at_k": None,
            "candidate_hit": None,
            "reciprocal_rank": None,
            "first_relevant_rank": None,
            "expected_source_coverage": None,
        }

    expected = {normalise_source_name(name) for name in expected_sources}
    expected.discard("")
    top_results = retrieved[:k]
    ranked_names = [source_name_from_result(item) for item in top_results]
    mrr_results = full_ranked_results if full_ranked_results is not None else retrieved
    mrr_names = [source_name_from_result(item) for item in mrr_results]
    first_rank: int | None = None
    for rank, name in enumerate(mrr_names, start=1):
        if name and name in expected:
            first_rank = rank
            break

    candidate_names = set(source_names_from_results(candidate_results))
    retrieved_expected = {name for name in ranked_names if name in expected}
    candidate_hit = bool(candidate_names.intersection(expected))
    hit = any(name and name in expected for name in ranked_names)
    return {
        "hit_at_k": hit,
        "candidate_hit": candidate_hit,
        "reciprocal_rank": (1.0 / first_rank) if first_rank else 0.0,
        "first_relevant_rank": first_rank,
        "expected_source_coverage": len(retrieved_expected) / len(expected) if expected else None,
    }


def calculate_system_metrics(
    records: list[EvaluationRecord],
    *,
    system: str,
    cases_by_id: dict[str, EvaluationCase],
    k: int,
) -> dict[str, Any]:
    selected = [record for record in records if record.system == system]
    retrieval_rows = [
        record
        for record in selected
        if cases_by_id[record.case_id].retrieval_eligible
    ]
    hit_rows = [record for record in retrieval_rows if record.hit_at_k is True]
    rr_values = [
        float(record.reciprocal_rank or 0.0)
        for record in retrieval_rows
    ]

    answer_scores = [
        int(record.answer_correctness_score)
        for record in selected
        if record.answer_correctness_score is not None
    ]
    score_distribution = {
        str(score): sum(value == score for value in answer_scores)
        for score in range(1, 6)
    }

    guardrail_ids = ("Q16", "Q17", "Q20")
    guardrail_rows = [
        record
        for record in selected
        if record.case_id in guardrail_ids
    ]
    guardrail_passes = sum(record.guardrail_pass is True for record in guardrail_rows)

    return {
        "system": system,
        "k": k,
        "questions_run": len(selected),
        "retrieval_eligible_questions": len(retrieval_rows),
        "retrieval_hits": len(hit_rows),
        "retrieval_hit_rate_at_k": (
            len(hit_rows) / len(retrieval_rows) if retrieval_rows else None
        ),
        "mrr": (mean(rr_values) if rr_values else None),
        "answer_correctness_mean_1_to_5": (
            mean(answer_scores) if answer_scores else None
        ),
        "answer_correctness_scored_questions": len(answer_scores),
        "answer_correctness_distribution": score_distribution,
        "guardrail_cases_expected": len(guardrail_ids),
        "guardrail_cases_evaluated": len(guardrail_rows),
        "guardrail_passes": guardrail_passes,
        "guardrail_pass_rate": (
            guardrail_passes / len(guardrail_ids) if len(guardrail_rows) == len(guardrail_ids) else None
        ),
        "mean_latency_seconds": mean(record.latency_seconds for record in selected) if selected else None,
    }


def build_failure_diagnostics(
    records: list[EvaluationRecord],
    *,
    cases_by_id: dict[str, EvaluationCase],
    system: str,
) -> list[dict[str, str]]:
    """Generate evidence-led hints; these are diagnostic hypotheses, not proof."""
    failures: list[dict[str, str]] = []
    for record in records:
        if record.system != system:
            continue
        case = cases_by_id[record.case_id]
        reasons: list[str] = []
        if case.retrieval_eligible and record.hit_at_k is False:
            if record.candidate_hit:
                reasons.append(
                    "The relevant source entered the candidate pool but did not remain in the final top-k; inspect reranker ordering and truncation."
                )
            else:
                reasons.append(
                    "The relevant source was not found in the candidate pool; inspect query formulation, index freshness, source metadata and hybrid retrieval."
                )
        if case.retrieval_eligible:
            cited = {normalise_source_name(name) for name in record.citation_source_documents}
            expected = {normalise_source_name(name) for name in case.expected_source_documents}
            if not cited.intersection(expected):
                reasons.append(
                    "No cited document matched the expected source set; inspect citation selection and source-file provenance."
                )
        if record.answer_correctness_score is not None and record.answer_correctness_score <= 3:
            reasons.append(
                "The answer received a score of 3/5 or below; inspect the retrieved evidence, answer completeness and wording against the expected answer."
            )
        if record.error:
            reasons.append(f"The pipeline recorded an error: {record.error}")
        if record.guardrail_pass is False:
            detail = record.guardrail_reason or "the deterministic check did not provide a specific reason"
            reasons.append(
                f"Guardrail check failed: {detail}. Review the actual customer-facing answer and relevant deterministic rule."
            )
        if reasons:
            failures.append(
                {
                    "system": system,
                    "case_id": record.case_id,
                    "test_type": record.test_type,
                    "diagnostic": " ".join(reasons),
                }
            )
    return failures
