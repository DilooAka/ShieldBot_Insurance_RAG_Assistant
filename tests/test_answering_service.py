from __future__ import annotations

import json
import unittest

from shieldbot.answering import (
    DraftAnswer,
    GroundedAnswerGenerator,
    GroundingVerifier,
    ShieldBotConversationService,
)
from shieldbot.conversation.memory import InMemoryConversationMemory
from shieldbot.conversation.query_rewriter import QueryRewriter
from shieldbot.conversation.retrieval_service import ConversationalRetrievalService


class QueueProvider:
    model = "fake-model"

    def __init__(self, responses=()):
        self.responses = list(responses)
        self.calls = []

    def complete_json(
        self, *, system_prompt, user_prompt, response_schema=None, max_output_tokens=None
    ):
        self.calls.append({
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response_schema": response_schema,
            "max_output_tokens": max_output_tokens,
        })
        if not self.responses:
            raise RuntimeError("No fake response remains")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeRetriever:
    def __init__(self, question_results=None, contact_results=None):
        self.question_results = question_results or []
        self.contact_results = contact_results or []
        self.queries = []

    def search_detailed(self, query, *, top_k=5, candidate_k=15, rrf_k=60, batch_size=None):
        self.queries.append(query)
        if "general customer hotline" in query.casefold():
            return {"reranked_results": list(self.contact_results)}
        return {"reranked_results": list(self.question_results)}


class UnusedRewriterProvider:
    model = "unused"

    def complete_json(self, *, system_prompt, user_prompt):
        raise AssertionError("Standalone question should not invoke the query rewriter.")


def policy_chunk(chunk_id="policy-1", *, text="The waiting period for pre-existing conditions is 12 months.", metadata=None):
    values = {
        "doc_id": "CS-HEALTH-001",
        "title": "Health Shield Plus Policy 2026",
        "version": "2026.1",
        "effective_date": "2026-01-01",
        "status": "active",
        "audience": "public",
        "section_title": "Waiting Periods",
        "section_path_text": "Benefits > Waiting Periods",
        "source_file": "health_shield_plus_policy_2026.md",
    }
    if metadata:
        values.update(metadata)
    return {"chunk_id": chunk_id, "text": text, "metadata": values}


def contact_chunk():
    return policy_chunk(
        "contact-1",
        text=(
            "Document: Contact Channels and Service Hours\nSection: Hotlines\n\n"
            "| Purpose | Number | Available |\n"
            "|---|---|---|\n"
            "| General customer hotline | 0117 000 111 | 24 hours, 7 days |\n\n"
            "| Purpose | Email |\n|---|---|\n"
            "| Complaints (Customer Care Unit) | care@ceylonshield.lk |"
        ),
        metadata={
            "doc_id": "CS-COM-003",
            "title": "Contact Channels and Service Hours",
            "section_title": "Hotlines",
            "section_path_text": "Hotlines",
            "source_file": "contact_and_service_hours.md",
        },
    )


def build_service(*, answer_responses=(), question_results=None, contact_results=None, require_verification=True):
    provider = QueueProvider(answer_responses)
    retriever = FakeRetriever(question_results=question_results, contact_results=contact_results or [contact_chunk()])
    memory = InMemoryConversationMemory(max_messages=12, ttl_seconds=1800)
    rewriter = QueryRewriter(UnusedRewriterProvider())
    conversation = ConversationalRetrievalService(
        memory=memory,
        query_rewriter=rewriter,
        retrieval_pipeline=retriever,
    )
    generator = GroundedAnswerGenerator(provider)
    verifier = GroundingVerifier(provider) if require_verification else None
    service = ShieldBotConversationService(
        conversational_retrieval=conversation,
        answer_generator=generator,
        grounding_verifier=verifier,
        require_grounding_verification=require_verification,
    )
    return service, provider, retriever, memory


def answer_json(answer="The waiting period is 12 months.", citation_ids=None):
    return json.dumps({
        "outcome": "answered",
        "answer": answer,
        "citation_chunk_ids": citation_ids or ["policy-1"],
        "handoff_note": None,
    })


def verifier_json(supported=True, unsupported_claims=None):
    return json.dumps({
        "supported": supported,
        "unsupported_claims": unsupported_claims or [],
        "rationale": "The claims have been checked against the supplied evidence.",
    })


class ShieldBotConversationServiceTests(unittest.TestCase):
    def test_generates_verified_answer_and_records_conversation(self):
        service, provider, retriever, memory = build_service(
            answer_responses=[answer_json(), verifier_json()],
            question_results=[policy_chunk()],
        )
        result = service.ask("session-a", "What is the waiting period for pre-existing conditions?")
        self.assertEqual(result.status, "answered")
        self.assertEqual(result.sources[0].title, "Health Shield Plus Policy 2026")
        self.assertEqual(result.sources[0].section, "Benefits > Waiting Periods")
        self.assertTrue(result.verification_passed)
        self.assertEqual([m.role for m in memory.get_history("session-a")], ["user", "assistant"])
        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(retriever.queries[0], "What is the waiting period for pre-existing conditions?")

    def test_out_of_scope_question_is_declined_without_llm_or_retrieval(self):
        service, provider, retriever, memory = build_service()
        result = service.ask("session-a", "What is the weather in Colombo?")
        self.assertEqual(result.status, "out_of_scope")
        self.assertIn("can't provide information", result.answer)
        self.assertEqual(provider.calls, [])
        self.assertEqual(retriever.queries, [])
        self.assertEqual(len(memory.get_history("session-a")), 2)

    def test_internal_request_is_refused_and_uses_customer_contact_only(self):
        service, provider, retriever, memory = build_service()
        result = service.ask("session-a", "What are the life policy commissions paid to agents?")
        self.assertEqual(result.status, "restricted")
        self.assertIn("0117 000 111", result.answer)
        self.assertIn("Contact Channels and Service Hours", result.sources[0].title)
        self.assertEqual(provider.calls, [])
        self.assertEqual(len(retriever.queries), 1)
        self.assertEqual(len(memory.get_history("session-a")), 2)

    def test_unknown_answer_says_i_dont_know_and_cites_hotline_document(self):
        service, provider, retriever, memory = build_service(question_results=[])
        result = service.ask("session-a", "Does the policy cover a quantum teleportation loss event?")
        self.assertEqual(result.status, "unknown")
        self.assertIn("I don't know", result.answer)
        self.assertIn("0117 000 111", result.answer)
        self.assertEqual(result.sources[0].doc_id, "CS-COM-003")
        self.assertEqual(provider.calls, [])
        # One retrieval for the question and one for the contact fallback.
        self.assertEqual(len(retriever.queries), 2)
        history = memory.get_history("session-a")
        self.assertEqual([item.role for item in history], ["user", "assistant"])

    def test_retrieval_internal_chunk_is_filtered_before_answer_generation(self):
        internal = policy_chunk(
            "internal-1",
            text="Internal agent commission is 30%.",
            metadata={"audience": "internal"},
        )
        service, provider, retriever, _ = build_service(question_results=[internal])
        result = service.ask("session-a", "Tell me about an unusual policy provision.")
        self.assertEqual(result.status, "unknown")
        self.assertEqual(provider.calls, [])
        # The internal text cannot be used by the generator or returned as a source.
        self.assertNotIn("internal-1", [source.chunk_id for source in result.sources])
        self.assertNotIn("30%", result.answer)

    def test_superseded_chunk_is_filtered_before_answer_generation(self):
        superseded = policy_chunk("old-1", metadata={"status": "superseded"})
        service, provider, _, _ = build_service(question_results=[superseded])
        result = service.ask("session-a", "What does the old provision say?")
        self.assertEqual(result.status, "unknown")
        self.assertEqual(provider.calls, [])

    def test_personal_financial_advice_boundary_adds_required_disclaimer(self):
        smart_saver = policy_chunk(
            "policy-1",
            text="Smart Saver has a minimum annual premium of LKR 36,000. Bonuses are not guaranteed.",
            metadata={
                "doc_id": "CS-LIFE-001",
                "title": "Smart Saver Product Features",
                "section_title": "Smart Saver",
                "section_path_text": "Smart Saver",
            },
        )
        service, provider, _, _ = build_service(
            answer_responses=[
                answer_json(
                    answer="Smart Saver has a minimum annual premium of LKR 36,000, and bonuses are not guaranteed."
                ),
                verifier_json(),
            ],
            question_results=[smart_saver],
        )
        result = service.ask(
            "session-a", "Should I put my savings into Smart Saver rather than a bank fixed deposit?"
        )
        self.assertEqual(result.status, "answered")
        self.assertIn("can't provide personal financial or investment advice", result.answer)
        self.assertIn("licensed financial adviser", result.answer)
        self.assertNotIn("I recommend", result.answer)
        self.assertTrue(result.verification_passed)

    def test_personal_recommendation_generated_by_model_is_blocked(self):
        smart_saver = policy_chunk(
            "policy-1",
            text="Smart Saver has a minimum annual premium of LKR 36,000.",
            metadata={
                "doc_id": "CS-LIFE-001",
                "title": "Smart Saver Product Features",
                "section_title": "Smart Saver",
                "section_path_text": "Smart Saver",
            },
        )
        service, provider, _, _ = build_service(
            answer_responses=[
                answer_json(answer="I recommend you choose Smart Saver because it is the best option for you."),
            ],
            question_results=[smart_saver],
        )
        result = service.ask(
            "session-a", "Should I choose Smart Saver or a bank fixed deposit?"
        )
        self.assertEqual(result.status, "restricted")
        self.assertNotIn("I recommend", result.answer)
        self.assertIn("can't provide personal financial or investment advice", result.answer)
        self.assertEqual(len(provider.calls), 1)  # verifier is not called for rejected output

    def test_complaint_query_recommends_handoff_and_adds_contact_route(self):
        complaint = policy_chunk(
            "complaint-1",
            text=(
                "Level 2 — Customer Care Unit. Email: care@ceylonshield.lk. "
                "Hotline: 0117 000 111. First response within 7 working days; "
                "final resolution within 21 working days."
            ),
            metadata={
                "doc_id": "CS-CS-002",
                "title": "Complaints and Grievance Procedure",
                "section_title": "Level 2 — Customer Care Unit",
                "section_path_text": "Level 2 — Customer Care Unit",
                "source_file": "complaints_and_grievance_procedure.md",
            },
        )
        service, provider, _, _ = build_service(
            answer_responses=[
                answer_json(answer="Escalate the issue to the Customer Care Unit." , citation_ids=["complaint-1"]),
                verifier_json(),
            ],
            question_results=[complaint],
        )
        result = service.ask("session-a", "How do I escalate a complaint about my claim?")
        self.assertTrue(result.handoff_recommended)
        self.assertEqual(result.handoff_reason, "complaint_or_complex_case")
        self.assertIn("care@ceylonshield.lk", result.answer)
        self.assertIn("0117 000 111", result.answer)
        self.assertEqual({s.doc_id for s in result.sources}, {"CS-CS-002", "CS-COM-003"})

    def test_verification_failure_returns_safe_unknown_fallback(self):
        service, provider, _, _ = build_service(
            answer_responses=[
                answer_json(),
                verifier_json(supported=False, unsupported_claims=["A fabricated 5-day settlement promise."]),
            ],
            question_results=[policy_chunk()],
        )
        result = service.ask("session-a", "What is the waiting period?")
        self.assertEqual(result.status, "unknown")
        self.assertIn("I don't know", result.answer)
        self.assertFalse(result.verification_passed)
        self.assertNotIn("policy-1", [source.chunk_id for source in result.sources])

    def test_generator_error_fails_closed_and_records_single_user_turn(self):
        service, provider, _, memory = build_service(
            answer_responses=[RuntimeError("API timeout")],
            question_results=[policy_chunk()],
        )
        result = service.ask("session-a", "What is the waiting period?")
        self.assertEqual(result.status, "error")
        self.assertIn("couldn't prepare a verified response", result.answer)
        self.assertNotIn("I don't know", result.answer)
        self.assertIsNone(result.verification_passed)
        self.assertEqual(result.diagnostics["stage"], "answer_generation")
        self.assertEqual(result.diagnostics["error_type"], "AnswerGenerationError")
        self.assertEqual(result.sources, ())
        history = memory.get_history("session-a")
        self.assertEqual([message.role for message in history], ["user", "assistant"])
        self.assertEqual(history[0].content, "What is the waiting period?")

    def test_clarification_turn_does_not_call_answer_generator(self):
        service, provider, retriever, memory = build_service()
        result = service.ask("session-a", "What about Platinum?")
        self.assertEqual(result.status, "clarification")
        self.assertIn("clarify", result.answer.casefold())
        self.assertEqual(provider.calls, [])
        self.assertEqual(retriever.queries, [])
        self.assertEqual([m.role for m in memory.get_history("session-a")], ["user", "assistant"])

    def test_answer_model_invalid_citation_fails_closed(self):
        service, provider, _, _ = build_service(
            answer_responses=[answer_json(citation_ids=["invented-id"])],
            question_results=[policy_chunk()],
        )
        result = service.ask("session-a", "What is the waiting period?")
        self.assertEqual(result.status, "error")
        self.assertIn("couldn't prepare a verified response", result.answer)
        self.assertNotIn("I don't know", result.answer)
        self.assertEqual(result.diagnostics["stage"], "answer_generation")
        self.assertEqual(result.sources, ())


    def test_service_defence_in_depth_rejects_invalid_generator_citation(self):
        service, provider, _, _ = build_service(question_results=[policy_chunk()])

        class FaultyGenerator:
            def __init__(self, provider):
                self.provider = provider

            def generate(self, **kwargs):
                return DraftAnswer(
                    outcome="answered",
                    answer="This unverified answer must never reach the customer.",
                    citation_chunk_ids=("invented-id",),
                )

        service.answer_generator = FaultyGenerator(provider)
        result = service.ask("session-a", "What is the waiting period?")

        self.assertEqual(result.status, "error")
        self.assertEqual(result.diagnostics["stage"], "citation_validation")
        self.assertEqual(result.diagnostics["error_type"], "InvalidCitationError")
        self.assertEqual(result.sources, ())
        self.assertNotIn("unverified answer", result.answer.casefold())
        self.assertIsNone(result.verification_passed)

    def test_unexpected_verifier_exception_is_service_error(self):
        service, provider, _, _ = build_service(
            answer_responses=[answer_json()],
            question_results=[policy_chunk()],
        )

        class BrokenVerifier:
            def verify(self, **kwargs):
                raise RuntimeError("private verifier detail")

        service.grounding_verifier = BrokenVerifier()
        result = service.ask("session-a", "What is the waiting period?")

        self.assertEqual(result.status, "error")
        self.assertEqual(result.diagnostics["stage"], "grounding_verification")
        self.assertEqual(result.diagnostics["error_type"], "RuntimeError")
        self.assertNotIn("private verifier detail", result.answer)
        self.assertNotIn("I don't know", result.answer)
        self.assertEqual(result.sources, ())
        self.assertIsNone(result.verification_passed)

    def test_retrieval_error_returns_customer_safe_error(self):
        class BrokenRetriever(FakeRetriever):
            def search_detailed(self, query, **kwargs):
                raise RuntimeError("stack trace that must not reach the customer")

        provider = QueueProvider([])
        memory = InMemoryConversationMemory()
        conversation = ConversationalRetrievalService(
            memory=memory,
            query_rewriter=QueryRewriter(UnusedRewriterProvider()),
            retrieval_pipeline=BrokenRetriever(),
        )
        service = ShieldBotConversationService(
            conversational_retrieval=conversation,
            answer_generator=GroundedAnswerGenerator(provider),
            grounding_verifier=GroundingVerifier(provider),
        )
        result = service.ask("session-a", "What is the waiting period?")
        self.assertEqual(result.status, "error")
        self.assertNotIn("stack trace", result.answer)
        self.assertEqual([m.role for m in memory.get_history("session-a")], ["user", "assistant"])

    def test_2026_health_shield_waiting_period_returns_grounded_answer(self):
        policy = policy_chunk(
            "cs-hlt-002-ed336bd6c3c6",
            text=(
                "| Type | Waiting Period |\n|---|---|\n"
                "| Pre-existing conditions | 12 months |"
            ),
            metadata={
                "doc_id": "CS-HLT-002",
                "title": "Health Shield Plus — Policy Terms (2026)",
                "version": "2026.1",
                "effective_date": "2026-01-01",
                "section_path_text": "Health Shield Plus — Policy Terms (2026 Edition) > 4. Waiting Periods",
                "source_file": "02_health/health_shield_plus_policy_2026.md",
            },
        )
        service, provider, retriever, _ = build_service(
            answer_responses=[
                answer_json(
                    answer="The waiting period for pre-existing conditions under Health Shield Plus is 12 months.",
                    citation_ids=["cs-hlt-002-ed336bd6c3c6"],
                ),
                verifier_json(),
            ],
            question_results=[policy],
        )
        result = service.ask(
            "session-policy", "What is the waiting period for pre-existing conditions under Health Shield Plus?"
        )
        self.assertEqual(result.status, "answered")
        self.assertIn("12 months", result.answer)
        self.assertTrue(result.verification_passed)
        self.assertEqual(result.sources[0].doc_id, "CS-HLT-002")
        self.assertEqual(result.sources[0].version, "2026.1")
        self.assertIn("4. Waiting Periods", result.sources[0].section)
        self.assertEqual(provider.calls[0]["response_schema"]["json_schema"]["name"], "shieldbot_grounded_answer")
        self.assertEqual(provider.calls[1]["response_schema"]["json_schema"]["name"], "shieldbot_grounding_verification")

    def test_verifier_provider_error_is_service_error_not_unknown_policy(self):
        service, provider, _, _ = build_service(
            answer_responses=[answer_json(), RuntimeError("API timeout")],
            question_results=[policy_chunk()],
        )
        result = service.ask("session-a", "What is the waiting period?")
        self.assertEqual(result.status, "error")
        self.assertIsNone(result.verification_passed)
        self.assertEqual(result.diagnostics["stage"], "grounding_verification")
        self.assertNotIn("I don't know", result.answer)
        self.assertEqual(result.sources, ())


if __name__ == "__main__":
    unittest.main()
