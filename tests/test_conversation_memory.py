import unittest

from shieldbot.conversation import InMemoryConversationMemory


class FakeClock:
    def __init__(self):
        self.value = 100.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class ConversationMemoryTests(unittest.TestCase):
    def test_new_session_has_empty_history(self):
        memory = InMemoryConversationMemory()
        self.assertEqual(memory.get_history("session-a"), [])

    def test_messages_are_returned_in_order(self):
        memory = InMemoryConversationMemory()
        memory.add_message("session-a", "user", "Question")
        memory.add_message("session-a", "assistant", "Answer")
        history = memory.get_history("session-a")
        self.assertEqual([item.role for item in history], ["user", "assistant"])
        self.assertEqual([item.content for item in history], ["Question", "Answer"])

    def test_sessions_are_isolated(self):
        memory = InMemoryConversationMemory()
        memory.add_message("session-a", "user", "Gold plan question")
        memory.add_message("session-b", "user", "Motor policy question")
        self.assertIn("Gold", memory.get_history("session-a")[0].content)
        self.assertIn("Motor", memory.get_history("session-b")[0].content)
        self.assertEqual(len(memory.get_history("session-a")), 1)

    def test_history_is_bounded(self):
        memory = InMemoryConversationMemory(max_messages=3)
        for index in range(5):
            memory.add_message("session-a", "user", f"Question {index}")
        self.assertEqual([m.content for m in memory.get_history("session-a")], [
            "Question 2", "Question 3", "Question 4"
        ])

    def test_clear_session_removes_history(self):
        memory = InMemoryConversationMemory()
        memory.add_message("session-a", "user", "Question")
        memory.clear_session("session-a")
        self.assertEqual(memory.get_history("session-a"), [])

    def test_ttl_expires_session(self):
        clock = FakeClock()
        memory = InMemoryConversationMemory(ttl_seconds=60, clock=clock)
        memory.add_message("session-a", "user", "Question")
        clock.advance(61)
        self.assertEqual(memory.get_history("session-a"), [])

    def test_rejects_invalid_role(self):
        memory = InMemoryConversationMemory()
        with self.assertRaises(ValueError):
            memory.add_message("session-a", "system", "Not allowed")

    def test_rejects_empty_session_id(self):
        memory = InMemoryConversationMemory()
        with self.assertRaises(ValueError):
            memory.get_history(" ")


if __name__ == "__main__":
    unittest.main()
