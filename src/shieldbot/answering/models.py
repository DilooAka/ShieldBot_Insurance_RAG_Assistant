"""Typed models for grounded ShieldBot answers and source citations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


AnswerStatus = Literal[
    "answered",
    "clarification",
    "out_of_scope",
    "restricted",
    "unknown",
    "error",
    "conversational",
]


@dataclass(frozen=True)
class SourceCitation:
    """A verified reference to one retrieved, customer-visible knowledge chunk."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    version: str
    effective_date: str
    source_file: str


@dataclass(frozen=True)
class EvidenceChunk:
    """Evidence sent to the answer model, with complete citation provenance."""

    chunk_id: str
    text: str
    source: SourceCitation


@dataclass(frozen=True)
class DraftAnswer:
    """Untrusted structured output from the answer-generation model."""

    outcome: Literal["answered", "insufficient_evidence"]
    answer: str
    citation_chunk_ids: tuple[str, ...] = ()
    handoff_note: str | None = None


@dataclass(frozen=True)
class VerificationResult:
    """Result of the separate evidence-grounding verification call."""

    supported: bool
    unsupported_claims: tuple[str, ...] = ()
    rationale: str = ""


@dataclass(frozen=True)
class CustomerAnswer:
    """Final application response, ready for a chat UI or API."""

    status: AnswerStatus
    original_question: str
    answer: str
    sources: tuple[SourceCitation, ...] = ()
    standalone_query: str | None = None
    handoff_recommended: bool = False
    handoff_reason: str | None = None
    verification_passed: bool | None = None
    model_name: str | None = None
    diagnostics: dict[str, str] = field(default_factory=dict)

    @property
    def has_citations(self) -> bool:
        return bool(self.sources)
