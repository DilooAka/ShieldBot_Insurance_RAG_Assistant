from __future__ import annotations

import unittest
from types import SimpleNamespace

from shieldbot.answering.service import ShieldBotConversationService
from shieldbot.conversation.memory import InMemoryConversationMemory
from shieldbot.conversation.query_rewriter import QueryRewriter
from shieldbot.conversation.retrieval_service import ConversationalRetrievalService


class UnusedRewriterProvider:
    model = "fake-rewriter"

    def complete_json(self, *, system_prompt, user_prompt):
        raise AssertionError("Standalone policy question should not require rewrite in this test.")


class FakeRetriever:
    def __init__(self):
        self.queries = []

    def search_detailed(self, query, **kwargs):
        self.queries.append(query)
        return {"reranked_results": []}


class ConversationalIntentServiceTests(unittest.TestCase):
    def build_service(self):
        memory = InMemoryConversationMemory(max_messages=12, ttl_seconds=1800)
        retriever = FakeRetriever()
        conversation = ConversationalRetrievalService(
            memory=memory,
            query_rewriter=QueryRewriter(UnusedRewriterProvider()),
            retrieval_pipeline=retriever,
        )
        answer_generator = SimpleNamespace(provider=SimpleNamespace(model="fake-answer-model"))
        service = ShieldBotConversationService(
            conversational_retrieval=conversation,
            answer_generator=answer_generator,
            grounding_verifier=None,
            require_grounding_verification=False,
        )
        return service, retriever, memory

    def test_introduction_is_answered_without_policy_retrieval_or_llm(self):
        service, retriever, memory = self.build_service()
        result = service.ask("session-dinesh", "Hi I am Dinesh")

        self.assertEqual(result.status, "conversational")
        self.assertEqual(result.diagnostics.get("intent"), "introduction")
        self.assertIn("Nice to meet you, Dinesh", result.answer)
        self.assertEqual(result.sources, ())
        self.assertIsNone(result.verification_passed)
        self.assertEqual(retriever.queries, [])
        self.assertEqual(
            [(item.role, item.content) for item in memory.get_history("session-dinesh")],
            [
                ("user", "Hi I am Dinesh"),
                ("assistant", result.answer),
            ],
        )

    def test_greeting_is_answered_without_contact_fallback(self):
        service, retriever, memory = self.build_service()
        result = service.ask("session-a", "Hello!")

        self.assertEqual(result.status, "conversational")
        self.assertEqual(result.diagnostics.get("intent"), "greeting")
        self.assertEqual(retriever.queries, [])
        self.assertFalse(result.handoff_recommended)
        self.assertEqual(len(memory.get_history("session-a")), 2)

    def test_acknowledgement_turn_is_kept_in_session_memory(self):
        service, retriever, memory = self.build_service()
        result = service.ask("session-a", "Thank you")

        self.assertEqual(result.status, "conversational")
        self.assertEqual(result.diagnostics.get("intent"), "gratitude")
        self.assertEqual(retriever.queries, [])
        self.assertEqual([m.role for m in memory.get_history("session-a")], ["user", "assistant"])

    def test_mixed_greeting_and_policy_question_continues_to_rag(self):
        service, retriever, _ = self.build_service()
        result = service.ask("session-a", "Hi, what is the waiting period for Health Shield Plus?")

        self.assertNotEqual(result.status, "conversational")
        self.assertGreaterEqual(len(retriever.queries), 1)
        self.assertEqual(retriever.queries[0], "Hi, what is the waiting period for Health Shield Plus?")

    def test_greeting_plus_out_of_scope_question_remains_guarded(self):
        service, retriever, _ = self.build_service()
        result = service.ask("session-a", "Hi, what is the weather in Colombo?")

        self.assertEqual(result.status, "out_of_scope")
        self.assertEqual(retriever.queries, [])

    def test_name_and_history_are_isolated_between_sessions(self):
        service, retriever, memory = self.build_service()
        service.ask("session-one", "Hi, I am Dinesh")
        service.ask("session-two", "Hello")

        first_history = memory.get_history("session-one")
        second_history = memory.get_history("session-two")
        self.assertIn("Dinesh", first_history[-1].content)
        self.assertNotIn("Dinesh", " ".join(item.content for item in second_history))
        self.assertEqual(retriever.queries, [])


if __name__ == "__main__":
    unittest.main()
