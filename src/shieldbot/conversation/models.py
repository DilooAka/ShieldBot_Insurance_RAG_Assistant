"""Typed data structures for conversation memory and query rewriting."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal


ChatRole = Literal["user", "assistant"]
RewriteSource = Literal["passthrough", "llm", "fallback"]


@dataclass(frozen=True)
class ChatMessage:
    role: ChatRole
    content: str
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass(frozen=True)
class QueryRewriteResult:
    original_question: str
    standalone_query: str | None
    is_follow_up: bool
    needs_clarification: bool
    clarification_question: str | None
    rewrite_source: RewriteSource
    model_name: str | None = None
    error: str | None = None

    @property
    def can_retrieve(self) -> bool:
        return not self.needs_clarification and bool(self.standalone_query)
