"""Bounded, session-isolated in-memory conversation history.

This is the local/coursework adapter. A production multi-instance deployment
can replace it with Redis or a database-backed implementation without changing
the query rewriter's interface.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import threading
import time
from typing import Callable, Literal

from .models import ChatMessage


@dataclass
class _SessionState:
    messages: list[ChatMessage] = field(default_factory=list)
    last_access: float = 0.0


class InMemoryConversationMemory:
    """Thread-safe conversation memory with TTL and bounded message history."""

    def __init__(
        self,
        *,
        max_messages: int = 12,
        ttl_seconds: int = 1800,
        max_sessions: int = 1000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_messages < 2:
            raise ValueError("max_messages must be at least 2.")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than zero.")
        if max_sessions <= 0:
            raise ValueError("max_sessions must be greater than zero.")

        self.max_messages = int(max_messages)
        self.ttl_seconds = int(ttl_seconds)
        self.max_sessions = int(max_sessions)
        self._clock = clock
        self._sessions: OrderedDict[str, _SessionState] = OrderedDict()
        self._lock = threading.RLock()

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")
        if len(session_id) > 200:
            raise ValueError("session_id cannot exceed 200 characters.")
        return session_id.strip()

    @staticmethod
    def _validate_message(role: str, content: str) -> tuple[str, str]:
        if role not in ("user", "assistant"):
            raise ValueError("role must be either 'user' or 'assistant'.")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("message content must be a non-empty string.")
        clean_content = content.strip()
        if len(clean_content) > 8000:
            raise ValueError("message content cannot exceed 8000 characters.")
        return role, clean_content

    def _remove_expired(self, now: float) -> None:
        expired = [
            session_id
            for session_id, state in self._sessions.items()
            if now - state.last_access > self.ttl_seconds
        ]
        for session_id in expired:
            self._sessions.pop(session_id, None)

    def _get_or_create_state(self, session_id: str, now: float) -> _SessionState:
        self._remove_expired(now)
        state = self._sessions.get(session_id)
        if state is None:
            while len(self._sessions) >= self.max_sessions:
                self._sessions.popitem(last=False)
            state = _SessionState(last_access=now)
            self._sessions[session_id] = state
        else:
            state.last_access = now
            self._sessions.move_to_end(session_id)
        return state

    def get_history(self, session_id: str) -> list[ChatMessage]:
        clean_session_id = self._validate_session_id(session_id)
        with self._lock:
            now = self._clock()
            state = self._sessions.get(clean_session_id)
            self._remove_expired(now)
            if state is None or clean_session_id not in self._sessions:
                return []
            state.last_access = now
            self._sessions.move_to_end(clean_session_id)
            return list(state.messages)

    def add_message(self, session_id: str, role: Literal["user", "assistant"], content: str) -> None:
        clean_session_id = self._validate_session_id(session_id)
        clean_role, clean_content = self._validate_message(role, content)
        with self._lock:
            now = self._clock()
            state = self._get_or_create_state(clean_session_id, now)
            state.messages.append(ChatMessage(role=clean_role, content=clean_content))
            if len(state.messages) > self.max_messages:
                state.messages = state.messages[-self.max_messages :]
            state.last_access = now
            self._sessions.move_to_end(clean_session_id)

    def clear_session(self, session_id: str) -> None:
        clean_session_id = self._validate_session_id(session_id)
        with self._lock:
            self._sessions.pop(clean_session_id, None)

    def session_count(self) -> int:
        with self._lock:
            self._remove_expired(self._clock())
            return len(self._sessions)
