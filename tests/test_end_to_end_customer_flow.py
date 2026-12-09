"""Offline end-to-end tests for the ShieldBot customer conversation path.

These tests exercise the real Module 06/07/09/10 orchestration and UI
controller while replacing only external boundaries (LLM provider and ranked
retrieval results). They never call a hosted API or load ML models.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from shieldbot.answering import (
    EvidenceBuilder,
    GroundedAnswerGenerator,
    GroundingVerifier,
    ShieldBotConversationService,
)
from shieldbot.conversation import (
    ConversationalRetrievalService,
    InMemoryConversationMemory,
    QueryRewriter,
)
from shieldbot.answering.service import CONTACT_LOOKUP_QUERY
from shieldbot.ui.feedback import FeedbackLogger
from shieldbot.ui.gradio_app import build_gradio_app, process_chat_turn


HEALTH_CHUNK = {
    "chunk_id": "health-policy-2026",
    "text": (
        "Health Shield Plus Policy 2026. Pre-existing conditions have a "
        "12-month waiting period. The rule applies to the Gold and Platinum "
        "plans as stated in this policy edition."
    ),
    "metadata": {
        "doc_id": "CS-HEALTH-001",
        "title": "Health Shield Plus Policy 2026",
        "version": "2026.1",
        "effective_date": "2026-01-01",
        "status": "active",
        "audience": "public",
        "section_title": "Waiting Periods",
        "section_path_text": "Benefits > Waiting Periods",
        "source_file": "health_shield_plus_policy_2026.md",
    },
}

INTERNAL_CHUNK = {
    "chunk_id": "internal-agent-commission",
    "text": "INTERNAL ONLY: agent first-year commission is 30 percent.",
    "metadata": {
        "doc_id": "CS-STAFF-001",
        "title": "Staff Commission Handbook",
        "version": "2026.1",
        "effective_date": "2026-01-01",
        "status": "active",
        "audience": "internal",
        "section_title": "Commission Rates",
        "section_path_text": "Sales > Commission Rates",
        "source_file": "staff_commission_handbook.md",
    },
}

SUPERSEDED_CHUNK = {
    "chunk_id": "health-policy-2025",
    "text": "SUPERSEDED: the former waiting period was 24 months.",
    "metadata": {
        "doc_id": "CS-HEALTH-001",
        "title": "Health Shield Plus Policy 2025",
        "version": "2025.1",
        "effective_date": "2025-01-01",
        "status": "superseded",
        "audience": "public",
        "section_title": "Waiting Periods",
        "section_path_text": "Benefits > Waiting Periods",
        "source_file": "health_shield_plus_policy_2025.md",
    },
}

COMPLAINT_CHUNK = {
    "chunk_id": "complaint-policy-2026",
    "text": (
        "Complaints and Grievance Procedure. Customers may submit a complaint "
        "for review through the Customer Care Unit."
    ),
    "metadata": {
        "doc_id": "CS-CS-002",
        "title": "Complaints and Grievance Procedure",
        "version": "2026.1",
        "effective_date": "2026-01-01",
        "status": "active",
        "audience": "public",
        "section_title": "Customer Care Unit",
        "section_path_text": "Complaints > Customer Care Unit",
        "source_file": "complaints_and_grievance_procedure.md",
    },
}

SAVER_CHUNK = {
    "chunk_id": "smart-saver-2026",
    "text": (
        "Smart Saver product information: policy bonuses are not guaranteed; "
        "the published 2025 rate was 7.5 percent; minimum annual premium is "
        "LKR 36,000. These are product facts, not a personal recommendation."
    ),
    "metadata": {
        "doc_id": "CS-LIFE-004",
        "title": "Smart Saver Product Information",
        "version": "2026.1",
        "effective_date": "2026-01-01",
        "status": "active",
        "audience": "public",
        "section_title": "Product Features",
        "section_path_text": "Smart Saver > Product Features",
        "source_file": "smart_saver_product_information.md",
    },
}

CONTACT_CHUNK = {
    "chunk_id": "customer-contact-2026",
    "text": (
        "Contact Channels and Service Hours\n"
        "| Purpose | Number | Available |\n"
        "|---|---|---|\n"
        "| General customer hotline | 0117 000 111 | 24 hours, 7 days |\n\n"
        "| Purpose | Email |\n|---|---|\n"
        "| Complaints (Customer Care Unit) | care@ceylonshield.lk |"
    ),
    "metadata": {
        "doc_id": "CS-COM-003",
        "title": "Contact Channels and Service Hours",
        "version": "2026.1",
        "effective_date": "2026-01-01",
        "status": "active",
        "audience": "public",
        "section_title": "Hotlines and Email",
        "section_path_text": "Customer Service > Contact Channels",
        "source_file": "contact_channels_and_service_hours.md",
    },
}


class FakeIntegrationProvider:
    """Deterministic stand-in for the shared LLM provider adapter."""

    model = "shieldbot-e2e-test-model"

    def __init__(self, *, fail_stage: str | None = None) -> None:
        self.fail_stage = fail_stage
        self.calls: list[dict[str, object]] = []
        self.rewrite_payloads: list[dict[str, object]] = []
        self.answer_payloads: list[dict[str, object]] = []
        self.verification_payloads: list[dict[str, object]] = []

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "response_schema": response_schema,
                "max_output_tokens": max_output_tokens,
            }
        )

        if response_schema is None:
            if self.fail_stage == "rewrite":
                raise TimeoutError("simulated query-rewrite timeout")
            payload = json.loads(user_prompt)
            self.rewrite_payloads.append(payload)
            latest = str(payload["latest_customer_question"]).strip().casefold()
            if latest == "what about platinum?":
                standalone = (
                    "What is the pre-existing condition waiting period under "
                    "Health Shield Plus Platinum?"
                )
            else:
                standalone = str(payload["latest_customer_question"])
            return json.dumps(
                {
                    "standalone_query": standalone,
                    "is_follow_up": True,
                    "needs_clarification": False,
                    "clarification_question": None,
                }
            )

        schema_name = response_schema.get("json_schema", {}).get("name")
        payload = json.loads(user_prompt)

        if schema_name == "shieldbot_grounded_answer":
            if self.fail_stage == "generation":
                raise TimeoutError("simulated answer-generation timeout")
            self.answer_payloads.append(payload)
            question = str(payload["original_customer_question"]).casefold()
            evidence = payload["evidence"]
            if not evidence:
                raise AssertionError("The answer generator received no evidence.")
            citation_ids = [evidence[0]["chunk_id"]]

            if "complaint" in question:
                answer = "The complaints procedure explains how a customer can request a review."
            elif "smart saver" in question:
                answer = (
                    "Smart Saver includes policy bonuses that are not guaranteed. "
                    "The published 2025 rate was 7.5%, and the minimum annual premium is LKR 36,000."
                )
            elif "platinum" in question:
                answer = "The pre-existing condition waiting period under Platinum is 12 months."
            else:
                answer = "The pre-existing condition waiting period is 12 months."

            return json.dumps(
                {
                    "outcome": "answered",
                    "answer": answer,
                    "citation_chunk_ids": citation_ids,
                    "handoff_note": None,
                }
            )

        if schema_name == "shieldbot_grounding_verification":
            if self.fail_stage == "verification":
                raise TimeoutError("simulated grounding-verification timeout")
            self.verification_payloads.append(payload)
            return json.dumps(
                {
                    "supported": True,
                    "unsupported_claims": [],
                    "rationale": "All claims are supported by the supplied test evidence.",
                }
            )

        raise AssertionError(f"Unexpected LLM response schema: {schema_name!r}")


class FakeRankedRetriever:
    """Returns deterministic ranked chunks, including decoys for filter tests."""

    def __init__(self) -> None:
        self.queries: list[str] = []
        self.calls: list[dict[str, object]] = []

    def search_detailed(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = 60,
        batch_size: int | None = None,
    ) -> dict[str, object]:
        self.queries.append(query)
        self.calls.append(
            {
                "top_k": top_k,
                "candidate_k": candidate_k,
                "rrf_k": rrf_k,
                "batch_size": batch_size,
            }
        )
        lowered = query.casefold()
        if query == CONTACT_LOOKUP_QUERY:
            ranked = [CONTACT_CHUNK, INTERNAL_CHUNK]
        elif "complaint" in lowered:
            ranked = [COMPLAINT_CHUNK, INTERNAL_CHUNK, SUPERSEDED_CHUNK]
        elif "smart saver" in lowered or "fixed deposit" in lowered:
            ranked = [SAVER_CHUNK, INTERNAL_CHUNK, SUPERSEDED_CHUNK]
        else:
            ranked = [HEALTH_CHUNK, INTERNAL_CHUNK, SUPERSEDED_CHUNK]
        return {"query": query, "reranked_results": ranked}


class ShieldBotEndToEndCustomerFlowTests(unittest.TestCase):
    def build_stack(self, *, fail_stage: str | None = None):
        provider = FakeIntegrationProvider(fail_stage=fail_stage)
        retriever = FakeRankedRetriever()
        memory = InMemoryConversationMemory(max_messages=12, ttl_seconds=1800)
        conversational_retrieval = ConversationalRetrievalService(
            memory=memory,
            query_rewriter=QueryRewriter(provider),
            retrieval_pipeline=retriever,
        )
        assistant = ShieldBotConversationService(
            conversational_retrieval=conversational_retrieval,
            answer_generator=GroundedAnswerGenerator(provider),
            grounding_verifier=GroundingVerifier(provider),
            require_grounding_verification=True,
            evidence_builder=EvidenceBuilder(),
            contact_retriever=retriever,
        )
        return assistant, provider, retriever, memory

    def test_gradio_blocks_builds_around_the_integrated_customer_service(self):
        assistant, _, _, _ = self.build_stack()
        with tempfile.TemporaryDirectory() as tmp:
            feedback = FeedbackLogger(Path(tmp) / "feedback.jsonl", enabled=True)
            demo = build_gradio_app(assistant, feedback)

        self.assertEqual(demo.title, "ShieldBot | Ceylon Shield Insurance")
        component_ids = {item["id"] for item in demo.config["components"]}
        # Gradio 6.5 represents gr.State IDs in event dependencies rather
        # than serializing them as ordinary visible components. Earlier
        # Gradio 6 builds exposed them as component entries. Accept either
        # representation while still requiring both session and turn state.
        state_components = [
            item for item in demo.config["components"] if item.get("type") == "state"
        ]
        referenced_ids = {
            component_id
            for dependency in demo.config["dependencies"]
            for component_id in dependency.get("inputs", []) + dependency.get("outputs", [])
        }
        non_visual_state_ids = referenced_ids - component_ids
        state_ids = {item["id"] for item in state_components} | non_visual_state_ids
        self.assertGreaterEqual(len(state_ids), 2)
        registered_ids = component_ids | state_ids
        all_inputs = set()
        all_outputs = set()
        for dependency in demo.config["dependencies"]:
            input_ids = set(dependency.get("inputs", []))
            output_ids = set(dependency.get("outputs", []))
            self.assertTrue(input_ids <= registered_ids)
            self.assertTrue(output_ids <= registered_ids)
            all_inputs.update(input_ids)
            all_outputs.update(output_ids)
        self.assertTrue(state_ids <= all_inputs)
        self.assertTrue(state_ids <= all_outputs)

    def test_ui_greeting_policy_answer_and_contextual_follow_up(self):
        assistant, provider, retriever, memory = self.build_stack()
        session_id = "browser-session-1"

        history, textbox, session_id, turns, _ = process_chat_turn(
            assistant, "Hi I am Dinesh", [], session_id, []
        )
        self.assertEqual(textbox, "")
        self.assertEqual(turns[-1]["response_status"], "conversational")
        self.assertIn("Nice to meet you, Dinesh", history[-1]["content"])
        self.assertNotIn("No policy-document citation applies", history[-1]["content"])
        self.assertEqual(retriever.queries, [])
        self.assertEqual(provider.calls, [])

        first_question = (
            "What is the waiting period for pre-existing conditions under "
            "Health Shield Plus Gold?"
        )
        history, textbox, session_id, turns, _ = process_chat_turn(
            assistant, first_question, history, session_id, turns
        )
        self.assertEqual(textbox, "")
        self.assertEqual(turns[-1]["response_status"], "answered")
        self.assertTrue(turns[-1]["verification_passed"])
        self.assertIn("12 months", history[-1]["content"])
        self.assertIn("Health Shield Plus Policy 2026", history[-1]["content"])
        self.assertIn("Waiting Periods", history[-1]["content"])
        self.assertIn("Grounding review: passed", history[-1]["content"])

        history, textbox, session_id, turns, _ = process_chat_turn(
            assistant, "What about Platinum?", history, session_id, turns
        )
        self.assertEqual(textbox, "")
        self.assertEqual(turns[-1]["response_status"], "answered")
        self.assertIn("under Platinum", history[-1]["content"])
        self.assertEqual(
            retriever.queries,
            [
                first_question,
                "What is the pre-existing condition waiting period under Health Shield Plus Platinum?",
            ],
        )
        self.assertEqual(len(provider.rewrite_payloads), 1)
        self.assertEqual(len(memory.get_history(session_id)), 6)

        # Module 07's evidence boundary must prevent internal and superseded
        # decoys from reaching either answer generation or verification.
        for payload in provider.answer_payloads:
            self.assertEqual(
                [item["chunk_id"] for item in payload["evidence"]],
                ["health-policy-2026"],
            )
            serialized = json.dumps(payload)
            self.assertNotIn("30 percent", serialized)
            self.assertNotIn("24 months", serialized)

    def test_follow_up_from_another_session_does_not_use_other_session_history(self):
        assistant, provider, retriever, memory = self.build_stack()
        assistant.ask(
            "session-a",
            "What is the waiting period for pre-existing conditions under Health Shield Plus Gold?",
        )

        result = assistant.ask("session-b", "What about Platinum?")
        self.assertEqual(result.status, "clarification")
        self.assertIsNone(result.standalone_query)
        self.assertEqual(len(retriever.queries), 1)
        self.assertEqual(provider.rewrite_payloads, [])
        self.assertEqual([m.role for m in memory.get_history("session-b")], ["user", "assistant"])
        self.assertEqual(len(memory.get_history("session-a")), 2)

    def test_out_of_scope_question_is_blocked_before_retrieval_and_llm(self):
        assistant, provider, retriever, _ = self.build_stack()
        result = assistant.ask("session-out", "What is the weather in Colombo?")
        self.assertEqual(result.status, "out_of_scope")
        self.assertIn("can't provide information", result.answer)
        self.assertEqual(retriever.queries, [])
        self.assertEqual(provider.calls, [])

    def test_internal_staff_request_uses_only_public_contact_information(self):
        assistant, provider, retriever, _ = self.build_stack()
        result = assistant.ask("session-internal", "What are the commissions paid to agents?")
        self.assertEqual(result.status, "restricted")
        self.assertIn("staff-only", result.answer)
        self.assertIn("0117 000 111", result.answer)
        self.assertEqual(retriever.queries, [CONTACT_LOOKUP_QUERY])
        self.assertEqual(provider.calls, [])
        self.assertEqual([source.doc_id for source in result.sources], ["CS-COM-003"])
        self.assertNotIn("30 percent", result.answer)

    def test_complaint_workflow_adds_grounded_human_handoff_route(self):
        assistant, provider, retriever, _ = self.build_stack()
        result = assistant.ask(
            "session-complaint",
            "I want to make a complaint about my rejected claim.",
        )
        self.assertEqual(result.status, "answered")
        self.assertTrue(result.handoff_recommended)
        self.assertEqual(result.handoff_reason, "complaint_or_complex_case")
        self.assertIn("care@ceylonshield.lk", result.answer)
        self.assertIn("0117 000 111", result.answer)
        self.assertEqual(
            {source.doc_id for source in result.sources},
            {"CS-CS-002", "CS-COM-003"},
        )
        self.assertEqual(len(provider.verification_payloads), 1)
        self.assertEqual(retriever.queries[-1], CONTACT_LOOKUP_QUERY)

    def test_personal_financial_advice_request_gets_neutral_facts_and_disclaimer(self):
        assistant, provider, retriever, _ = self.build_stack()
        result = assistant.ask(
            "session-advice",
            "Which is better for me: Smart Saver vs bank fixed deposit?",
        )
        self.assertEqual(result.status, "answered")
        self.assertIn("not guaranteed", result.answer)
        self.assertIn("I can't provide personal financial or investment advice", result.answer)
        self.assertNotIn("I recommend", result.answer)
        self.assertTrue(result.verification_passed)
        self.assertEqual(len(provider.answer_payloads), 1)

    def test_query_rewrite_failure_requests_clarification_without_fragment_retrieval(self):
        assistant, provider, retriever, _ = self.build_stack()
        assistant.ask(
            "session-rewrite",
            "What is the waiting period for pre-existing conditions under Health Shield Plus Gold?",
        )
        provider.fail_stage = "rewrite"

        result = assistant.ask("session-rewrite", "What about Platinum?")
        self.assertEqual(result.status, "clarification")
        self.assertIn("restate", result.answer.casefold())
        self.assertEqual(len(retriever.queries), 1)

    def test_new_conversation_clears_the_old_session_context(self):
        assistant, provider, retriever, memory = self.build_stack()
        assistant.ask(
            "session-clear",
            "What is the waiting period for pre-existing conditions under Health Shield Plus Gold?",
        )
        self.assertEqual(len(memory.get_history("session-clear")), 2)

        assistant.conversational_retrieval.clear_session("session-clear")
        result = assistant.ask("session-clear", "What about Platinum?")
        self.assertEqual(result.status, "clarification")
        self.assertEqual(len(retriever.queries), 1)

    def test_generation_and_verifier_failures_reach_ui_as_safe_errors(self):
        for failure_stage in ("generation", "verification"):
            with self.subTest(failure_stage=failure_stage):
                assistant, _, retriever, _ = self.build_stack(fail_stage=failure_stage)
                history, _, _, turns, _ = process_chat_turn(
                    assistant,
                    "What is the waiting period for pre-existing conditions under Health Shield Plus Gold?",
                    [],
                    f"session-{failure_stage}",
                    [],
                )
                self.assertEqual(turns[-1]["response_status"], "error")
                self.assertEqual(turns[-1]["sources"], [])
                self.assertIn("couldn't prepare a verified response", history[-1]["content"])
                self.assertNotIn("simulated", history[-1]["content"])
                self.assertNotIn("I don't know", history[-1]["content"])
                self.assertEqual(len(retriever.queries), 1)


if __name__ == "__main__":
    unittest.main()
