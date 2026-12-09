"""LLM answer generation constrained to retrieved evidence."""

from __future__ import annotations

import json
from typing import Any, Protocol

from .evidence import evidence_to_payload
from .models import DraftAnswer, EvidenceChunk
from .schemas import ANSWER_JSON_SCHEMA


class _JSONChatProvider(Protocol):
    model: str

    def complete_json(
        self, *, system_prompt: str, user_prompt: str,
        response_schema: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> str: ...


class AnswerGenerationError(RuntimeError):
    """Raised when generated output does not meet the answer contract."""


class GroundedAnswerGenerator:
    """Generate a customer answer using only a bounded evidence bundle."""

    def __init__(
        self,
        provider: _JSONChatProvider,
        *,
        max_answer_chars: int = 5_000,
        max_output_tokens: int = 700,
    ) -> None:
        if max_answer_chars <= 0:
            raise ValueError("max_answer_chars must be positive.")
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive.")
        self.provider = provider
        self.max_answer_chars = int(max_answer_chars)
        self.max_output_tokens = int(max_output_tokens)

    def generate(
        self,
        *,
        original_question: str,
        standalone_query: str,
        evidence: tuple[EvidenceChunk, ...] | list[EvidenceChunk],
        handoff_recommended: bool = False,
        financial_advice_boundary: bool = False,
    ) -> DraftAnswer:
        if not isinstance(original_question, str) or not original_question.strip():
            raise ValueError("original_question must be non-empty.")
        if not isinstance(standalone_query, str) or not standalone_query.strip():
            raise ValueError("standalone_query must be non-empty.")
        if not evidence:
            raise ValueError("At least one evidence chunk is required for generation.")

        allowed_ids = {item.chunk_id for item in evidence}
        user_payload = {
            "original_customer_question": original_question.strip(),
            "standalone_search_query": standalone_query.strip(),
            "handoff_recommended": bool(handoff_recommended),
            "financial_advice_boundary": bool(financial_advice_boundary),
            "evidence": evidence_to_payload(evidence),
        }
        try:
            raw = self.provider.complete_json(
                system_prompt=self._system_prompt_for_flags(
                    handoff_recommended=handoff_recommended,
                    financial_advice_boundary=financial_advice_boundary,
                ),
                user_prompt=json.dumps(user_payload, ensure_ascii=False),
                response_schema=ANSWER_JSON_SCHEMA,
                max_output_tokens=self.max_output_tokens,
            )
        except Exception as exc:
            raise AnswerGenerationError(
                f"Answer generation failed ({type(exc).__name__})."
            ) from exc

        data = self._parse_json(raw)
        expected_keys = {"outcome", "answer", "citation_chunk_ids", "handoff_note"}
        if set(data) != expected_keys:
            raise AnswerGenerationError("The answer model returned an unexpected JSON schema.")

        outcome = data["outcome"]
        answer = data["answer"]
        citation_ids = data["citation_chunk_ids"]
        handoff_note = data["handoff_note"]

        if outcome not in {"answered", "insufficient_evidence"}:
            raise AnswerGenerationError("The answer model returned an invalid outcome.")
        if not isinstance(answer, str) or len(answer) > self.max_answer_chars:
            raise AnswerGenerationError("The answer text is invalid or exceeds the configured limit.")
        if not isinstance(citation_ids, list) or len(citation_ids) > len(allowed_ids):
            raise AnswerGenerationError("The answer model returned invalid citation IDs.")
        if any(not isinstance(item, str) or not item.strip() for item in citation_ids):
            raise AnswerGenerationError("Citation IDs must be non-empty strings.")
        if len(set(citation_ids)) != len(citation_ids):
            raise AnswerGenerationError("Duplicate citation IDs are not permitted.")
        if not set(citation_ids).issubset(allowed_ids):
            raise AnswerGenerationError("The answer model cited a source that was not retrieved.")
        if handoff_note is not None and not isinstance(handoff_note, str):
            raise AnswerGenerationError("handoff_note must be a string or null.")

        if outcome == "insufficient_evidence":
            if answer.strip() or citation_ids:
                raise AnswerGenerationError(
                    "Insufficient-evidence output must not contain an answer or citations."
                )
            return DraftAnswer(outcome=outcome, answer="", citation_chunk_ids=())

        if not answer.strip() or not citation_ids:
            raise AnswerGenerationError(
                "Answered output requires non-empty text and at least one citation."
            )

        clean_note = handoff_note.strip()[:600] if isinstance(handoff_note, str) and handoff_note.strip() else None
        return DraftAnswer(
            outcome="answered",
            answer=answer.strip(),
            citation_chunk_ids=tuple(citation_ids),
            handoff_note=clean_note,
        )

    @staticmethod
    def _system_prompt_for_flags(
        *, handoff_recommended: bool, financial_advice_boundary: bool
    ) -> str:
        from .prompts import ANSWER_SYSTEM_PROMPT

        additions = []
        if handoff_recommended:
            additions.append(
                "THIS TURN REQUIRES A HUMAN-HANDOFF RECOMMENDATION: explain the relevant official contact/escalation route supported by evidence."
            )
        if financial_advice_boundary:
            additions.append(
                "THIS TURN HAS A PERSONAL FINANCIAL-ADVICE BOUNDARY: provide neutral verified product facts only; do not recommend, rank or select an option for the customer. Clearly state that you cannot provide personal financial/investment advice and suggest a licensed financial adviser or authorised insurance representative."
            )
        return ANSWER_SYSTEM_PROMPT + ("\n\nTURN-SPECIFIC CONSTRAINTS\n" + "\n".join(additions) if additions else "")

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any]:
        if not isinstance(raw, str) or not raw.strip():
            raise AnswerGenerationError("The answer model returned an empty response.")
        try:
            data = json.loads(raw.strip())
        except json.JSONDecodeError as exc:
            raise AnswerGenerationError("The answer model did not return valid JSON.") from exc
        if not isinstance(data, dict):
            raise AnswerGenerationError("The answer model response must be a JSON object.")
        return data
