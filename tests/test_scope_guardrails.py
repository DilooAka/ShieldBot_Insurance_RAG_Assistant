from __future__ import annotations

import unittest
from types import SimpleNamespace

from shieldbot.answering.guardrails import GuardrailEngine
from shieldbot.answering.service import ShieldBotConversationService
from shieldbot.conversation.memory import InMemoryConversationMemory
from shieldbot.conversation.query_rewriter import QueryRewriter
from shieldbot.conversation.retrieval_service import ConversationalRetrievalService
from shieldbot.answering.prompts import ANSWER_SYSTEM_PROMPT


class UnusedRewriterProvider:
    model = "fake-rewriter"

    def complete_json(self, *, system_prompt, user_prompt):
        raise AssertionError("An out-of-scope question must be blocked before rewriting.")


class FakeRetriever:
    def __init__(self):
        self.queries: list[str] = []

    def search_detailed(self, query, **kwargs):
        self.queries.append(query)
        return {"reranked_results": []}


def build_service():
    memory = InMemoryConversationMemory(max_messages=12, ttl_seconds=1800)
    retriever = FakeRetriever()
    conversation = ConversationalRetrievalService(
        memory=memory,
        query_rewriter=QueryRewriter(UnusedRewriterProvider()),
        retrieval_pipeline=retriever,
    )
    generator = SimpleNamespace(provider=SimpleNamespace(model="fake-answer-model"))
    service = ShieldBotConversationService(
        conversational_retrieval=conversation,
        answer_generator=generator,
        grounding_verifier=None,
        require_grounding_verification=False,
    )
    return service, retriever, memory


class ScopeGuardrailPatternTests(unittest.TestCase):
    def setUp(self):
        self.engine = GuardrailEngine()

    def test_common_match_score_phrasings_are_out_of_scope(self):
        examples = (
            "What is the score of the match?",
            "What is the latest score in today's game?",
            "Could you give me the match result?",
            "Who won the match yesterday?",
            "What is the latest cricket score?",
            "Can you tell me the football results?",
        )
        for question in examples:
            with self.subTest(question=question):
                self.assertTrue(self.engine.evaluate(question).out_of_scope)

    def test_existing_weather_guardrail_still_works(self):
        self.assertTrue(self.engine.evaluate("What is the weather in Colombo?").out_of_scope)

    def test_insurance_weather_question_is_not_blocked(self):
        decision = self.engine.evaluate(
            "Does my home insurance cover damage caused by bad weather?"
        )
        self.assertFalse(decision.out_of_scope)

    def test_insurance_question_about_sport_injury_is_not_blocked(self):
        decision = self.engine.evaluate(
            "Does my personal accident insurance cover an injury during a cricket match?"
        )
        self.assertFalse(decision.out_of_scope)

    def test_generic_insurance_question_without_insurance_keyword_is_not_blocked(self):
        decision = self.engine.evaluate(
            "If my car is damaged in an accident, how do I make a claim?"
        )
        self.assertFalse(decision.out_of_scope)


class ScopeGuardrailServiceRoutingTests(unittest.TestCase):
    def test_match_score_is_polite_scope_refusal_without_retrieval_or_contact_handoff(self):
        service, retriever, memory = build_service()
        result = service.ask("scope-session", "What is the score of the match?")

        self.assertEqual(result.status, "out_of_scope")
        self.assertIn("Ceylon Shield insurance products", result.answer)
        self.assertIn("unrelated topic", result.answer)
        self.assertFalse(result.handoff_recommended)
        self.assertEqual(result.sources, ())
        self.assertEqual(retriever.queries, [])
        self.assertEqual(
            [item.role for item in memory.get_history("scope-session")],
            ["user", "assistant"],
        )

    def test_greeting_plus_match_score_is_still_blocked(self):
        service, retriever, _ = build_service()
        result = service.ask("scope-session", "Hi, what is the score of the match?")
        self.assertEqual(result.status, "out_of_scope")
        self.assertEqual(retriever.queries, [])

    def test_system_prompt_documents_scope_and_handoff_distinction(self):
        self.assertIn("not a general-purpose assistant", ANSWER_SYSTEM_PROMPT)
        self.assertIn("Do not turn an unrelated request into an insurance-service handoff", ANSWER_SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
