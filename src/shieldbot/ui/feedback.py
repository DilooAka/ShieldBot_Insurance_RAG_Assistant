"""Privacy-conscious, bounded JSONL feedback logging for ShieldBot."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import threading
from itertools import islice
from typing import Any, Iterable
import uuid


_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<!\w)(?:\+94|0094|0)(?:[\s().-]*\d){8,10}(?!\w)")
_IDENTIFIER_RE = re.compile(
    r"\b(policy|claim|member|customer|account|NIC|passport)\s*"
    r"(?:number|no\.?|id|#)?\s*[:#-]?\s*[A-Z0-9][A-Z0-9/-]{4,}\b",
    re.IGNORECASE,
)


class FeedbackLogger:
    """Append redacted feedback without retaining raw session identifiers.

    Question, answer and source metadata are checked for common contact and
    labeled identifier patterns. Logs are size-rotated and created with
    owner-only permissions on POSIX systems. Rotation is thread-safe within
    this single-process application; it is not a multi-process log service.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        enabled: bool = True,
        max_bytes: int = 5 * 1024 * 1024,
        backup_count: int = 3,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be greater than zero.")
        if backup_count < 0 or backup_count > 20:
            raise ValueError("backup_count must be between 0 and 20.")
        self.path = Path(path).expanduser().resolve()
        self.enabled = bool(enabled)
        self.max_bytes = int(max_bytes)
        self.backup_count = int(backup_count)
        self._lock = threading.Lock()

    @staticmethod
    def _redact_text(value: Any, *, max_chars: int) -> str:
        cleaned = str(value)
        cleaned = _EMAIL_RE.sub("[email redacted]", cleaned)
        cleaned = _PHONE_RE.sub("[phone redacted]", cleaned)
        cleaned = _IDENTIFIER_RE.sub(
            lambda match: f"{match.group(1)} [identifier redacted]", cleaned
        )
        return cleaned[:max_chars]

    @staticmethod
    def _redact_question(question: str) -> str:
        """Backward-compatible helper retained for existing callers/tests."""
        return FeedbackLogger._redact_text(question, max_chars=4000)

    @staticmethod
    def _source_dicts(sources: Iterable[Any]) -> list[dict[str, str]]:
        keys = ("title", "section", "doc_id", "version", "effective_date")
        result: list[dict[str, str]] = []
        for source in islice(iter(sources or ()), 10):
            item: dict[str, str] = {}
            for key in keys:
                value = source.get(key, "") if isinstance(source, dict) else getattr(source, key, "")
                item[key] = FeedbackLogger._redact_text(value or "", max_chars=500)
            result.append(item)
        return result

    def _rotate_if_needed(self, incoming_bytes: int) -> None:
        try:
            current_size = self.path.stat().st_size
        except FileNotFoundError:
            current_size = 0
        if current_size + incoming_bytes <= self.max_bytes:
            return

        if self.backup_count == 0:
            self.path.unlink(missing_ok=True)
            return

        for index in range(self.backup_count, 0, -1):
            destination = Path(f"{self.path}.{index}")
            source = self.path if index == 1 else Path(f"{self.path}.{index - 1}")
            destination.unlink(missing_ok=True)
            if source.exists():
                os.replace(source, destination)

    def record_feedback(
        self,
        *,
        session_id: str,
        rating: str,
        question: str,
        answer: str,
        sources: Iterable[Any] = (),
        response_status: str = "unknown",
        verification_passed: bool | None = None,
    ) -> bool:
        """Append one event. Returns False when logging is disabled."""
        if not self.enabled:
            return False
        if rating not in {"helpful", "not_helpful"}:
            raise ValueError("rating must be 'helpful' or 'not_helpful'.")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")
        if len(session_id) > 200:
            raise ValueError("session_id cannot exceed 200 characters.")
        if verification_passed not in {True, False, None}:
            raise ValueError("verification_passed must be True, False or None.")

        session_hash = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
        record = {
            "feedback_id": str(uuid.uuid4()),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "session_hash": session_hash,
            "rating": rating,
            "question": self._redact_text(question, max_chars=4000),
            "answer": self._redact_text(answer, max_chars=12000),
            "sources": self._source_dicts(sources),
            "response_status": self._redact_text(response_status, max_chars=40),
            "verification_passed": verification_passed,
        }
        encoded = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        encoded_bytes = encoded.encode("utf-8")

        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            self._rotate_if_needed(len(encoded_bytes))
            flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            descriptor = os.open(self.path, flags, 0o600)
            try:
                if os.name == "posix":
                    os.fchmod(descriptor, 0o600)
                with os.fdopen(descriptor, "a", encoding="utf-8", newline="\n") as handle:
                    descriptor = -1
                    handle.write(encoded)
                    handle.flush()
            finally:
                if descriptor >= 0:
                    os.close(descriptor)
        return True
