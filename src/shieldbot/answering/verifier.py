"""Independent LLM-based grounding check for draft answers."""

from __future__ import annotations

import json
from typing import Any, Protocol

from .evidence import evidence_to_payload
from .models import DraftAnswer, EvidenceChunk, VerificationResult
from .prompts import VERIFIER_SYSTEM_PROMPT
from .schemas import VERIFIER_JSON_SCHEMA


class _JSONChatProvider(Protocol):
    model: str

    def complete_json(
        self, *, system_prompt: str, user_prompt: str,
        response_schema: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> str: ...


class GroundingVerificationError(RuntimeError):
    """Raised when a draft cannot be independently validated."""


class GroundingVerifier:
    """Ask a separate model call to audit every factual claim against evidence."""

    def __init__(self, provider: _JSONChatProvider, *, max_output_tokens: int = 350) -> None:
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive.")
        self.provider = provider
        self.max_output_tokens = int(max_output_tokens)

    def verify(
        self,
        *,
        question: str,
        draft: DraftAnswer,
        evidence: tuple[EvidenceChunk, ...] | list[EvidenceChunk],
    ) -> VerificationResult:
        allowed_ids = {item.chunk_id for item in evidence}
        if not set(draft.citation_chunk_ids).issubset(allowed_ids):
            raise GroundingVerificationError("Draft contains citations outside the evidence bundle.")

        payload = {
            "customer_question": question,
            "draft_answer": draft.answer,
            "draft_citation_chunk_ids": list(draft.citation_chunk_ids),
            "evidence": evidence_to_payload(evidence),
        }
        try:
            raw = self.provider.complete_json(
                system_prompt=VERIFIER_SYSTEM_PROMPT,
                user_prompt=json.dumps(payload, ensure_ascii=False),
                response_schema=VERIFIER_JSON_SCHEMA,
                max_output_tokens=self.max_output_tokens,
            )
        except Exception as exc:
            raise GroundingVerificationError(
                f"Grounding verification failed ({type(exc).__name__})."
            ) from exc

        try:
            data = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            raise GroundingVerificationError("The verifier did not return valid JSON.") from exc
        if not isinstance(data, dict) or set(data) != {"supported", "unsupported_claims", "rationale"}:
            raise GroundingVerificationError("The verifier returned an unexpected JSON schema.")
        if not isinstance(data["supported"], bool):
            raise GroundingVerificationError("Verifier 'supported' must be a boolean.")
        claims = data["unsupported_claims"]
        rationale = data["rationale"]
        if not isinstance(claims, list) or any(not isinstance(item, str) for item in claims):
            raise GroundingVerificationError("Verifier unsupported_claims must be a list of strings.")
        if not isinstance(rationale, str):
            raise GroundingVerificationError("Verifier rationale must be a string.")
        supported = data["supported"] and not claims
        return VerificationResult(
            supported=supported,
            unsupported_claims=tuple(item.strip()[:400] for item in claims if item.strip()),
            rationale=rationale.strip()[:1000],
        )
