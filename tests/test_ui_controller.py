from __future__ import annotations

import unittest
from types import SimpleNamespace

from shieldbot.ui.gradio_app import process_chat_turn, _trim_history


class FakeAssistant:
    def __init__(self, *, fail=False):
        self.fail = fail
        self.calls = []

    def ask(self, session_id, question, **kwargs):
        self.calls.append((session_id, question, kwargs))
        if self.fail:
            raise RuntimeError("private provider error")
        source = SimpleNamespace(
            title="Motor Policy Terms",
            section="Claims",
            doc_id="CS-MOT-001",
            version="2026.1",
            effective_date="2026-01-01",
        )
        return SimpleNamespace(
            answer=f"Here is the answer to: {question}",
            sources=(source,),
            status="answered",
            verification_passed=True,
            handoff_recommended=False,
        )


class ChatControllerTests(unittest.TestCase):
    def test_process_turn_calls_assistant_and_appends_answer_with_citation(self):
        assistant = FakeAssistant()
        history, textbox, session, turns, notice = process_chat_turn(
            assistant,
            "How do I make a claim?",
            [],
            "session-1",
            [],
        )
        self.assertEqual(len(assistant.calls), 1)
        self.assertEqual(assistant.calls[0][0], "session-1")
        self.assertEqual(textbox, "")
        self.assertEqual([item["role"] for item in history], ["user", "assistant"])
        self.assertIn("**Sources**", history[1]["content"])
        self.assertEqual(turns[0]["assistant_index"], 1)
        self.assertEqual(turns[0]["response_status"], "answered")
        self.assertIn("Like/Dislike", notice)

    def test_rejects_overlong_question_without_api_call(self):
        assistant = FakeAssistant()
        history, textbox, _, turns, notice = process_chat_turn(
            assistant,
            "x" * 21,
            [],
            "s",
            [],
            max_question_chars=20,
        )
        self.assertEqual(assistant.calls, [])
        self.assertEqual(history, [])
        self.assertEqual(textbox, "x" * 21)
        self.assertIn("under 20 characters", notice)
        self.assertEqual(turns, [])

    def test_empty_question_does_not_call_assistant(self):
        assistant = FakeAssistant()
        result = process_chat_turn(assistant, "  ", [], "s", [])
        self.assertEqual(assistant.calls, [])
        self.assertIn("Please enter", result[-1])

    def test_unexpected_error_is_neutral_and_does_not_leak_exception(self):
        assistant = FakeAssistant(fail=True)
        history, _, _, turns, _ = process_chat_turn(assistant, "Question?", [], "s", [])
        self.assertEqual(len(history), 2)
        self.assertIn("couldn't prepare a response", history[-1]["content"])
        self.assertNotIn("private provider error", history[-1]["content"])
        self.assertEqual(turns[0]["response_status"], "error")
        self.assertEqual(turns[0]["sources"], [])

    def test_history_trimming_reindexes_feedback_turns(self):
        history = []
        turns = []
        for index in range(6):
            history.extend([
                {"role": "user", "content": f"q{index}"},
                {"role": "assistant", "content": f"a{index}"},
            ])
            turns.append({"assistant_index": len(history) - 1, "question": f"q{index}"})
        trimmed_history, trimmed_turns = _trim_history(history, turns, max_messages=6)
        self.assertEqual(len(trimmed_history), 6)
        self.assertEqual([item["assistant_index"] for item in trimmed_turns], [1, 3, 5])
        self.assertEqual([item["question"] for item in trimmed_turns], ["q3", "q4", "q5"])

    def test_new_session_id_is_created_if_missing(self):
        assistant = FakeAssistant()
        _, _, session, _, _ = process_chat_turn(assistant, "Question?", [], None, [])
        self.assertTrue(session)
        self.assertNotEqual(session, "None")

    def test_feedback_disabled_notice_matches_hidden_controls(self):
        assistant = FakeAssistant()
        result = process_chat_turn(
            assistant, "Question?", [], "s", [], feedback_enabled=False
        )
        self.assertIn("Feedback logging is disabled", result[-1])


    def test_unexpected_error_log_does_not_include_raw_exception_message(self):
        assistant = FakeAssistant(fail=True)
        with self.assertLogs("shieldbot.ui.gradio_app", level="ERROR") as captured:
            process_chat_turn(assistant, "Question?", [], "s", [])
        rendered_logs = "\n".join(captured.output)
        self.assertIn("RuntimeError", rendered_logs)
        self.assertNotIn("private provider error", rendered_logs)


if __name__ == "__main__":
    unittest.main()
