"""Strict JSON Schema contracts for each ShieldBot LLM task."""

from __future__ import annotations

from typing import Any

ANSWER_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "shieldbot_grounded_answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "outcome": {
                    "type": "string",
                    "enum": ["answered", "insufficient_evidence"],
                },
                "answer": {"type": "string"},
                "citation_chunk_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "handoff_note": {
                    "anyOf": [{"type": "string"}, {"type": "null"}]
                },
            },
            "required": [
                "outcome",
                "answer",
                "citation_chunk_ids",
                "handoff_note",
            ],
            "additionalProperties": False,
        },
    },
}

VERIFIER_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "shieldbot_grounding_verification",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "supported": {"type": "boolean"},
                "unsupported_claims": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "rationale": {"type": "string"},
            },
            "required": ["supported", "unsupported_claims", "rationale"],
            "additionalProperties": False,
        },
    },
}
