"""Connect conversation memory and query rewriting to the reranked retriever."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .memory import InMemoryConversationMemory
from .models import QueryRewriteResult
from .query_rewriter import QueryRewriter


class _RerankedRetriever(Protocol):
    def search_detailed(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = 60,
        batch_size: int | None = None,
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class PreparedRetrievalTurn:
    session_id: str
    original_question: str
    rewrite: QueryRewriteResult
    retrieval_response: dict[str, Any] | None

    @property
    def needs_clarification(self) -> bool:
        return self.rewrite.needs_clarification


class ConversationalRetrievalService:
    """Prepare a customer turn, rewrite follow-ups, then retrieve evidence.

    The assistant's final response is added separately after answer generation
    (Module 07) by calling record_assistant_response().
    """

    def __init__(
        self,
        *,
        memory: InMemoryConversationMemory,
        query_rewriter: QueryRewriter,
        retrieval_pipeline: _RerankedRetriever,
    ) -> None:
        self.memory = memory
        self.query_rewriter = query_rewriter
        self.retrieval_pipeline = retrieval_pipeline

    def prepare_question(
        self,
        session_id: str,
        question: str,
        *,
        top_k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = 60,
        batch_size: int | None = None,
    ) -> PreparedRetrievalTurn:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        if candidate_k < top_k or top_k <= 0:
            raise ValueError("Require candidate_k >= top_k > 0.")

        history = self.memory.get_history(session_id)
        rewrite = self.query_rewriter.rewrite(question, history)
        self.memory.add_message(session_id, "user", question)

        if rewrite.needs_clarification or not rewrite.standalone_query:
            return PreparedRetrievalTurn(
                session_id=session_id,
                original_question=question.strip(),
                rewrite=rewrite,
                retrieval_response=None,
            )

        retrieval_response = self.retrieval_pipeline.search_detailed(
            rewrite.standalone_query,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            batch_size=batch_size,
        )
        return PreparedRetrievalTurn(
            session_id=session_id,
            original_question=question.strip(),
            rewrite=rewrite,
            retrieval_response=retrieval_response,
        )

    def record_assistant_response(self, session_id: str, answer: str) -> None:
        """Append the generated answer after Module 07 has produced it."""
        self.memory.add_message(session_id, "assistant", answer)

    def clear_session(self, session_id: str) -> None:
        self.memory.clear_session(session_id)
