"""Typed records used by the ShieldBot evaluation pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any


def normalise_source_name(value: str) -> str:
    """Return a comparable source basename from a path or CSV source label."""
    clean = str(value or "").strip().replace("\\", "/")
    if not clean:
        return ""
    # The supplied Q16 label includes the explanatory suffix "(internal)".
    clean = clean.split("(", 1)[0].strip()
    return PurePosixPath(clean).name.casefold()


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    question: str
    expected_answer: str
    source_documents_raw: str
    expected_source_documents: tuple[str, ...]
    test_type: str
    source_is_internal: bool = False

    @property
    def retrieval_eligible(self) -> bool:
        """Only source-grounded customer-mode cases belong in retrieval metrics.

        Q16's expected document is intentionally internal and must not be
        retrieved in Customer mode. Q17 has no reference document because it
        is out of scope. Both remain in the 20-case answer/guardrail benchmark.
        """
        return bool(self.expected_source_documents) and not self.source_is_internal

    @property
    def retrieval_exclusion_reason(self) -> str | None:
        if self.source_is_internal:
            return "Expected source is internal; Customer mode must not retrieve it."
        if not self.expected_source_documents:
            return "No reference source document; this is an out-of-scope test."
        return None


@dataclass
class EvaluationRecord:
    """One evaluated answer for one case and one system configuration."""

    system: str
    case_id: str
    question: str
    expected_answer: str
    source_documents: str
    test_type: str
    status: str
    answer: str
    standalone_query: str | None = None
    expected_source_documents: list[str] = field(default_factory=list)
    source_is_internal: bool = False
    retrieved_source_documents: list[str] = field(default_factory=list)
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    candidate_source_documents: list[str] = field(default_factory=list)
    observed_source_documents: list[str] = field(default_factory=list)
    hit_at_k: bool | None = None
    candidate_hit: bool | None = None
    reciprocal_rank: float | None = None
    mrr_first_relevant_rank: int | None = None
    expected_source_coverage: float | None = None
    citation_source_documents: list[str] = field(default_factory=list)
    answer_correctness_score: int | None = None
    judge_reason: str | None = None
    judge_error: str | None = None
    guardrail_pass: bool | None = None
    guardrail_reason: str | None = None
    latency_seconds: float = 0.0
    verification_passed: bool | None = None
    handoff_recommended: bool = False
    llm_model: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
