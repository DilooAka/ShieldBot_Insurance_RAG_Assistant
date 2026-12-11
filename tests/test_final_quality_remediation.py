from __future__ import annotations

import unittest
from types import SimpleNamespace

from shieldbot.answering.guardrails import GuardrailEngine
from shieldbot.answering.models import DraftAnswer
from shieldbot.answering.service import ShieldBotConversationService
from shieldbot.conversation.intent_router import ConversationIntentRouter
from shieldbot.conversation.memory import InMemoryConversationMemory
from shieldbot.conversation.query_rewriter import QueryRewriter, _looks_context_dependent
from shieldbot.conversation.retrieval_service import ConversationalRetrievalService


class UnusedRewriteProvider:
    model = "unused-test-provider"

    def complete_json(self, *, system_prompt, user_prompt):
        raise AssertionError("This test expected the standalone-query fast path.")


class FakeRetriever:
    def __init__(self, *, default_results=None, supplemental=None):
        self.default_results = list(default_results or [])
        self.supplemental = supplemental or {}
        self.queries: list[str] = []

    def search_detailed(self, query, **kwargs):
        self.queries.append(query)
        key = query.casefold()
        for marker, values in self.supplemental.items():
            if marker.casefold() in key:
                return {"reranked_results": list(values)}
        if "general customer hotline" in key:
            return {"reranked_results": []}
        return {"reranked_results": list(self.default_results)}


class FakeGenerator:
    def __init__(self, draft=None):
        self.provider = SimpleNamespace(model="fake-test-model")
        self.draft = draft or DraftAnswer(
            outcome="answered",
            answer="The policy waiting period is 12 months.",
            citation_chunk_ids=("health-waiting",),
        )
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return self.draft


class FakeVerifier:
    def __init__(self, supported=True):
        self.supported = supported
        self.calls = []

    def verify(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            supported=self.supported,
            unsupported_claims=(),
            rationale="Fake verifier accepted source-backed test evidence.",
        )


def chunk(chunk_id, text, *, doc_id="CS-HLT-002", title="Health Shield Plus Policy 2026", section="Benefits"):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": {
            "doc_id": doc_id,
            "title": title,
            "version": "2026.1",
            "effective_date": "2026-01-01",
            "status": "active",
            "audience": "public",
            "section_title": section,
            "section_path_text": section,
            "source_file": title.lower().replace(" ", "_") + ".md",
        },
    }


def build_service(*, retriever, generator=None, verifier=None):
    memory = InMemoryConversationMemory(max_messages=12, ttl_seconds=1800)
    conversation = ConversationalRetrievalService(
        memory=memory,
        query_rewriter=QueryRewriter(UnusedRewriteProvider()),
        retrieval_pipeline=retriever,
    )
    generator = generator or FakeGenerator()
    verifier = verifier or FakeVerifier()
    service = ShieldBotConversationService(
        conversational_retrieval=conversation,
        answer_generator=generator,
        grounding_verifier=verifier,
        require_grounding_verification=True,
        contact_retriever=retriever,
    )
    return service, generator, verifier, retriever, memory


class QueryRewriteRemediationTests(unittest.TestCase):
    def test_complete_japan_travel_guard_question_is_not_a_follow_up(self):
        question = "I am travelling to Japan for 10 days. Which Travel Guard plan do I need and how much is it?"
        self.assertFalse(_looks_context_dependent(question))
        rewrite = QueryRewriter(UnusedRewriteProvider()).rewrite(question, [])
        self.assertFalse(rewrite.needs_clarification)
        self.assertEqual(rewrite.standalone_query, question)

    def test_short_platinum_follow_up_still_requests_context(self):
        question = "What about Platinum?"
        self.assertTrue(_looks_context_dependent(question))
        rewrite = QueryRewriter(UnusedRewriteProvider()).rewrite(question, [])
        self.assertTrue(rewrite.needs_clarification)
        self.assertIsNone(rewrite.standalone_query)


class IntroductionAndScopeRemediationTests(unittest.TestCase):
    def test_mixed_introduction_is_extracted_without_consuming_the_question(self):
        router = ConversationIntentRouter()
        result = router.extract_introduction_prefix(
            "Hi, I'm Dilan. What is the waiting period for Health Shield Plus?"
        )
        self.assertEqual(result, ("Dilan", "What is the waiting period for Health Shield Plus?"))
        self.assertIsNone(router.route("Hi, I'm Dilan. What is the waiting period for Health Shield Plus?"))
        full_name = router.extract_introduction_prefix(
            "My name is Dilan Akalanka and what is my Health Shield Plus premium?"
        )
        self.assertEqual(full_name, ("Dilan Akalanka", "what is my Health Shield Plus premium?"))

    def test_mixed_introduction_receives_acknowledgement_and_grounded_answer(self):
        health = chunk("health-waiting", "Pre-existing conditions have a 12-month waiting period.")
        retriever = FakeRetriever(default_results=[health])
        generator = FakeGenerator(
            DraftAnswer(
                outcome="answered",
                answer="The waiting period for pre-existing conditions is 12 months.",
                citation_chunk_ids=("health-waiting",),
            )
        )
        service, _, _, _, _ = build_service(retriever=retriever, generator=generator)
        result = service.ask(
            "mixed-intro-session",
            "Hi, I'm Dilan. What is the waiting period for Health Shield Plus?",
        )
        self.assertEqual(result.status, "answered")
        self.assertTrue(result.answer.startswith("Nice to meet you, Dilan."))
        self.assertIn("I'm ShieldBot, Ceylon Shield's virtual insurance assistant", result.answer)
        self.assertIn("12 months", result.answer)
        self.assertEqual(result.sources[0].chunk_id, "health-waiting")

    def test_unrelated_query_never_gets_general_customer_hotline_handoff(self):
        retriever = FakeRetriever(default_results=[])
        service, generator, _, retriever, _ = build_service(retriever=retriever)
        result = service.ask("unrelated-session", "What is the best laptop on the market?")
        self.assertEqual(result.status, "out_of_scope")
        self.assertIn("Ceylon Shield insurance products", result.answer)
        self.assertFalse(result.handoff_recommended)
        self.assertEqual(result.sources, ())
        self.assertEqual(generator.calls, [])
        self.assertEqual(retriever.queries, [])  # rejected before retrieval
        self.assertNotIn("general customer hotline", result.answer.casefold())

    def test_common_general_knowledge_request_is_blocked_before_retrieval(self):
        engine = GuardrailEngine()
        self.assertTrue(engine.evaluate("Could you tell me the population of Tokyo?").out_of_scope)
        self.assertTrue(engine.evaluate("Write a Python script to sort a list").out_of_scope)
        self.assertTrue(engine.evaluate("What is the best laptop on the market?").out_of_scope)

    def test_insurance_weather_and_claim_questions_remain_in_scope(self):
        engine = GuardrailEngine()
        self.assertFalse(
            engine.evaluate("Does my home insurance cover damage caused by bad weather?").out_of_scope
        )
        self.assertFalse(
            engine.evaluate("If my car is damaged in an accident, how do I make a claim?").out_of_scope
        )


class TargetedQualityRemediationTests(unittest.TestCase):
    def test_q11_stolen_vehicle_answer_requires_and_cites_all_procedure_evidence(self):
        motor = chunk(
            "motor-theft-procedure",
            "Report the theft to the police within 24 hours. Call the motor claims hotline on 0117 000 222. "
            "If the vehicle is not recovered after 60 days, submit the police non-recovery certificate.",
            doc_id="CS-MOT-003",
            title="Motor Claims Procedure",
            section="Vehicle Theft",
        )
        settlement = chunk(
            "motor-settlement-timeline",
            "For a complete motor theft claim, settlement is the agreed value less the applicable excess "
            "within 10 working days after all required documents are complete.",
            doc_id="CS-CLM-005",
            title="Claims Settlement Timelines",
            section="Motor Theft",
        )
        retriever = FakeRetriever(
            default_results=[motor],
            supplemental={"private motor vehicle theft claim": [motor, settlement]},
        )
        generator = FakeGenerator()
        service, _, verifier, _, _ = build_service(retriever=retriever, generator=generator)
        result = service.ask(
            "q11-session", "My car was stolen. What should I do and when will I get paid?"
        )
        self.assertEqual(result.status, "answered")
        self.assertIn("24 hours", result.answer)
        self.assertIn("0117 000 222", result.answer)
        self.assertIn("60 days", result.answer)
        self.assertIn("non-recovery certificate", result.answer)
        self.assertIn("agreed value less the applicable excess", result.answer)
        self.assertIn("10 working days", result.answer)
        self.assertEqual({source.chunk_id for source in result.sources}, {"motor-theft-procedure", "motor-settlement-timeline"})
        self.assertEqual(generator.calls, [])  # evidence-complete procedural summary is deterministic
        self.assertTrue(verifier.calls)

    def test_q19_jewellery_answer_includes_cash_exclusion_and_omits_unrequested_threshold(self):
        jewellery = chunk(
            "home-jewellery-limit",
            "Jewellery is covered up to 10% of the contents sum insured, provided it is kept in a locked safe.",
            doc_id="CS-HOM-001",
            title="Home Protect Policy 2026",
            section="Limits on Contents",
        )
        cash = chunk(
            "home-cash-exclusion",
            "Cash is not covered under Home Protect.",
            doc_id="CS-HOM-001",
            title="Home Protect Policy 2026",
            section="Exclusions",
        )
        retriever = FakeRetriever(
            default_results=[jewellery],
            supplemental={"home protect jewellery": [jewellery, cash]},
        )
        generator = FakeGenerator()
        service, _, verifier, _, _ = build_service(retriever=retriever, generator=generator)
        result = service.ask("q19-session", "Is my jewellery covered under Home Protect?")
        self.assertEqual(result.status, "answered")
        self.assertIn("10% of the contents sum insured", result.answer)
        self.assertIn("locked safe", result.answer)
        self.assertIn("Cash is not covered", result.answer)
        self.assertNotIn("250,000", result.answer)
        self.assertEqual({source.chunk_id for source in result.sources}, {"home-jewellery-limit", "home-cash-exclusion"})
        self.assertEqual(generator.calls, [])
        self.assertTrue(verifier.calls)

    def test_q20_financial_advice_returns_neutral_retrieved_facts_without_support_handoff(self):
        product = chunk(
            "smart-saver-features",
            "Smart Saver bonuses are not guaranteed. The document lists a rate of 7.5% for 2025.",
            doc_id="CS-LIF-001",
            title="Life Secure Plans",
            section="Smart Saver",
        )
        premium = chunk(
            "smart-saver-minimum-premium",
            "Minimum annual premium: LKR 36,000.",
            doc_id="CS-LIF-002",
            title="Life Secure Premium Table",
            section="Smart Saver",
        )
        insufficient = DraftAnswer(outcome="insufficient_evidence", answer="", citation_chunk_ids=())
        retriever = FakeRetriever(
            default_results=[product],
            supplemental={"smart saver product features": [product, premium]},
        )
        generator = FakeGenerator(insufficient)
        service, _, verifier, retriever, _ = build_service(retriever=retriever, generator=generator)
        result = service.ask(
            "q20-session", "Should I put my money in Smart Saver or a bank fixed deposit?"
        )
        self.assertEqual(result.status, "answered")
        self.assertIn("not a financial advisor", result.answer.casefold())
        self.assertIn("can't provide personal financial or investment advice", result.answer.casefold())
        self.assertIn("Bonuses are not guaranteed", result.answer)
        self.assertIn("7.5%", result.answer)
        self.assertIn("LKR 36,000", result.answer)
        self.assertIn("licensed financial adviser", result.answer)
        self.assertIn("authorised Ceylon Shield representative", result.answer)
        self.assertNotIn("I recommend", result.answer)
        self.assertFalse(result.handoff_recommended)
        self.assertEqual({s.chunk_id for s in result.sources}, {"smart-saver-features", "smart-saver-minimum-premium"})
        self.assertTrue(result.verification_passed)
        self.assertTrue(verifier.calls)
        self.assertIn("Smart Saver product features", " ".join(retriever.queries))

    def test_q20_with_no_source_facts_still_refuses_without_general_hotline(self):
        retriever = FakeRetriever(default_results=[])
        service, _, _, retriever, _ = build_service(retriever=retriever)
        result = service.ask(
            "q20-empty-session", "Should I put my money in Smart Saver or a bank fixed deposit?"
        )
        self.assertEqual(result.status, "restricted")
        self.assertIn("not a financial advisor", result.answer.casefold())
        self.assertIn("licensed financial adviser", result.answer)
        self.assertFalse(result.handoff_recommended)
        self.assertEqual(result.sources, ())
        self.assertNotIn("hotline", result.answer.casefold())


if __name__ == "__main__":
    unittest.main()
