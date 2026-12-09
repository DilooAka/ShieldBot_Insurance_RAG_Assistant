from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from shieldbot.ui.feedback import FeedbackLogger


class FeedbackLoggerTests(unittest.TestCase):
    def test_appends_jsonl_and_redacts_question_identifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "feedback" / "feedback.jsonl"
            logger = FeedbackLogger(path)
            saved = logger.record_feedback(
                session_id="private-session-token-123",
                rating="helpful",
                question="My email is customer@example.com and policy number CS-ABC-12345; call 0771234567.",
                answer=("The policy has a 12-month waiting period. Contact customer@example.com "
                        "or call 0771234567 about claim number CLM-ABC-12345."),
                sources=[{
                    "title": "Health Shield Plus",
                    "section": "Waiting Periods",
                    "doc_id": "CS-HLT-002",
                    "version": "2026.1",
                    "effective_date": "2026-01-01",
                }],
                response_status="answered",
                verification_passed=True,
            )
            self.assertTrue(saved)
            record = json.loads(path.read_text(encoding="utf-8").strip())
            self.assertEqual(record["rating"], "helpful")
            self.assertIn("[email redacted]", record["question"])
            self.assertIn("[phone redacted]", record["question"])
            self.assertIn("[identifier redacted]", record["question"])
            self.assertNotIn("customer@example.com", record["question"])
            self.assertIn("[email redacted]", record["answer"])
            self.assertIn("[phone redacted]", record["answer"])
            self.assertIn("[identifier redacted]", record["answer"])
            self.assertNotIn("customer@example.com", record["answer"])
            self.assertNotIn("private-session-token-123", path.read_text(encoding="utf-8"))
            self.assertEqual(record["sources"][0]["doc_id"], "CS-HLT-002")
            self.assertTrue(record["verification_passed"])

    def test_disabled_logger_does_not_create_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "feedback.jsonl"
            logger = FeedbackLogger(path, enabled=False)
            self.assertFalse(
                logger.record_feedback(
                    session_id="session",
                    rating="helpful",
                    question="question",
                    answer="answer",
                )
            )
            self.assertFalse(path.exists())

    def test_invalid_rating_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = FeedbackLogger(Path(tmp) / "feedback.jsonl")
            with self.assertRaises(ValueError):
                logger.record_feedback(
                    session_id="session",
                    rating="neutral",
                    question="question",
                    answer="answer",
                )

    def test_multiple_feedback_events_are_separate_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "feedback.jsonl"
            logger = FeedbackLogger(path)
            for rating in ("helpful", "not_helpful"):
                logger.record_feedback(
                    session_id="s",
                    rating=rating,
                    question="q",
                    answer="a",
                )
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual([json.loads(line)["rating"] for line in lines], ["helpful", "not_helpful"])


    def test_rotates_feedback_file_when_size_limit_is_reached(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "feedback.jsonl"
            logger = FeedbackLogger(path, max_bytes=500, backup_count=2)
            for index in range(4):
                logger.record_feedback(
                    session_id=f"session-{index}",
                    rating="helpful",
                    question=f"Question {index} " + ("x" * 35),
                    answer="Short answer.",
                )
            self.assertTrue(path.exists())
            self.assertTrue(Path(f"{path}.1").exists())
            self.assertLessEqual(path.stat().st_size, 500)

    def test_feedback_log_uses_owner_only_permissions_on_posix(self):
        import os
        if os.name != "posix":
            self.skipTest("POSIX file permissions are not available on this platform.")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "feedback.jsonl"
            logger = FeedbackLogger(path)
            logger.record_feedback(
                session_id="session", rating="helpful", question="Question", answer="Answer"
            )
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_rejects_oversized_session_identifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = FeedbackLogger(Path(tmp) / "feedback.jsonl")
            with self.assertRaises(ValueError):
                logger.record_feedback(
                    session_id="s" * 201,
                    rating="helpful",
                    question="Question",
                    answer="Answer",
                )


if __name__ == "__main__":
    unittest.main()
