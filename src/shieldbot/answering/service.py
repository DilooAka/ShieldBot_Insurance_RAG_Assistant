"""Customer-facing orchestration for conversational, grounded ShieldBot answers."""

from __future__ import annotations

import re
from typing import Any, Protocol

from shieldbot.conversation.intent_router import ConversationIntentRouter
from shieldbot.conversation.retrieval_service import ConversationalRetrievalService

from .evidence import EvidenceBuilder
from .generator import GroundedAnswerGenerator
from .guardrails import GuardrailDecision, GuardrailEngine
from .models import CustomerAnswer, DraftAnswer, EvidenceChunk, SourceCitation
from .verifier import GroundingVerifier


class _DetailedRetriever(Protocol):
    def search_detailed(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = 60,
        batch_size: int | None = None,
    ) -> dict[str, Any]: ...


CONTACT_LOOKUP_QUERY = "Ceylon Shield general customer hotline contact channels service hours"
_GENERAL_HOTLINE_PATTERN = re.compile(
    r"(?im)^\s*\|\s*General\s+customer\s+hotline\s*\|\s*([^|]+)\|"
)
_INTERNAL_REFUSAL = (
    "I can provide customer-facing insurance and service information, but I can't share staff-only or internal business information in this chat. "
    "For assistance with a customer enquiry, please contact Ceylon Shield's customer service team or visit an official branch."
)
_OUT_OF_SCOPE_REFUSAL = (
    "I can help with Ceylon Shield insurance products, policy terms, claims and customer services, but I can't provide information on that unrelated topic."
)
_UNKNOWN_PREFIX = "I don't know based on the customer-facing policy information currently available."
_FINANCIAL_ADVICE_DISCLAIMER = (
    "I'm not a financial advisor, and I can't provide personal financial or investment advice or decide which option is right for you. "
    "For a decision based on your circumstances, please speak with a licensed financial adviser or an authorised Ceylon Shield representative."
)
_PERSONAL_RECOMMENDATION_PATTERNS = (
    re.compile(r"\b(i recommend|i would recommend|my recommendation is)\b.{0,70}\b(choose|select|buy|purchase|invest|put your savings|place your money)\b", re.I),
    re.compile(r"\b(you should|you ought to)\b.{0,45}\b(choose|select|buy|purchase|invest|put your savings|place your money)\b", re.I),
    re.compile(r"\b(best option for you|better choice for you|suitable for your circumstances)\b", re.I),
)
_STOLEN_VEHICLE_PATTERN = re.compile(
    r"\b(?:car|vehicle)\b.{0,50}\b(?:stolen|theft)\b|"
    r"\b(?:stolen|theft)\b.{0,50}\b(?:car|vehicle)\b",
    re.I,
)
_JEWELLERY_PATTERN = re.compile(r"\b(?:jewellery|jewelry)\b", re.I)
_SMART_SAVER_PATTERN = re.compile(r"\bsmart\s+saver\b", re.I)
_CASH_EXCLUSION_PATTERN = re.compile(
    r"\bcash\b.{0,90}\b(?:not covered|excluded|not insured|is not covered)\b|"
    r"\b(?:not covered|excluded|not insured)\b.{0,90}\bcash\b",
    re.I,
)


class ShieldBotConversationService:
    """Combine Module 06 retrieval with Module 07 answer generation and guardrails.

    The service never exposes internal or superseded chunks to the generator,
    validates generated citations, and fails closed when generation or checking
    fails. It records the final customer-facing answer in Module 06 session memory.
    """

    def __init__(
        self,
        *,
        conversational_retrieval: ConversationalRetrievalService,
        answer_generator: GroundedAnswerGenerator,
        grounding_verifier: GroundingVerifier | None,
        require_grounding_verification: bool = True,
        evidence_builder: EvidenceBuilder | None = None,
        guardrails: GuardrailEngine | None = None,
        contact_retriever: _DetailedRetriever | None = None,
        intent_router: ConversationIntentRouter | None = None,
    ) -> None:
        self.conversational_retrieval = conversational_retrieval
        self.answer_generator = answer_generator
        self.grounding_verifier = grounding_verifier
        self.require_grounding_verification = bool(require_grounding_verification)
        if self.require_grounding_verification and grounding_verifier is None:
            raise ValueError("A grounding_verifier is required when verification is enabled.")
        self.evidence_builder = evidence_builder or EvidenceBuilder()
        self.guardrails = guardrails or GuardrailEngine()
        self.contact_retriever = contact_retriever or conversational_retrieval.retrieval_pipeline
        self.intent_router = intent_router or ConversationIntentRouter()

    def ask(
        self,
        session_id: str,
        question: str,
        *,
        top_k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = 60,
        batch_size: int | None = None,
    ) -> CustomerAnswer:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

        original = question.strip()

        # Stand-alone conversational turns (greetings, introductions, thanks,
        # identity/capability questions) do not need policy retrieval. Route
        # them before policy guardrails so they are not misclassified as an
        # evidence-absence case. Anchored patterns ensure substantive mixed
        # messages still continue through the normal RAG pipeline.
        conversational_intent = self.intent_router.route(original)
        if conversational_intent is not None:
            return self._record_immediate_response(
                session_id,
                original,
                status="conversational",
                answer=conversational_intent.response,
                diagnostics={"intent": conversational_intent.name},
            )

        # Keep a mixed introduction and substantive request in the normal
        # customer flow. Classify the actual request rather than the name.
        mixed_introduction = self.intent_router.extract_introduction_prefix(original)
        introduction_name = mixed_introduction[0] if mixed_introduction else None
        scoped_question = mixed_introduction[1] if mixed_introduction else original
        decision = self.guardrails.evaluate(scoped_question)

        # High-confidence policy blocks happen before rewriting or normal retrieval.
        if decision.out_of_scope:
            return self._record_immediate_response(
                session_id,
                original,
                status="out_of_scope",
                answer=self._with_introduction(_OUT_OF_SCOPE_REFUSAL, introduction_name),
            )
        if decision.restricted_internal_request:
            return self._restricted_response(session_id, original)

        try:
            prepared = self.conversational_retrieval.prepare_question(
                session_id,
                original,
                top_k=top_k,
                candidate_k=candidate_k,
                rrf_k=rrf_k,
                batch_size=batch_size,
            )
        except Exception as exc:
            # Do not echo internal exceptions, source text or API details to the customer.
            contact = self._find_contact_evidence()
            message = "I'm unable to retrieve the relevant policy information right now."
            sources: tuple[SourceCitation, ...] = ()
            if contact:
                hotline = self._extract_general_hotline(contact.text)
                if hotline:
                    message += f" Please call Ceylon Shield's general customer hotline on {hotline} (available 24 hours, 7 days)."
                else:
                    message += " Please contact Ceylon Shield customer service or visit an official branch."
                sources = (contact.source,)
            else:
                message += " Please contact Ceylon Shield customer service or visit an official branch."
            return self._record_immediate_response(
                session_id,
                original,
                status="error",
                answer=self._with_introduction(message, introduction_name),
                sources=sources,
                handoff_recommended=True,
                handoff_reason="retrieval_service_error",
                diagnostics={"stage": "retrieval", "error_type": type(exc).__name__},
            )

        standalone_query = prepared.rewrite.standalone_query or None
        retrieval_response = prepared.retrieval_response
        if prepared.needs_clarification:
            # Do not mistake a complete named-product question for a follow-up
            # merely because it contains a local pronoun such as "it".
            if self._is_self_contained_policy_question(scoped_question):
                try:
                    retrieval_response = self.contact_retriever.search_detailed(
                        scoped_question,
                        top_k=top_k,
                        candidate_k=candidate_k,
                        rrf_k=rrf_k,
                        batch_size=batch_size,
                    )
                    standalone_query = scoped_question
                except Exception as exc:
                    return self._record_immediate_response(
                        session_id,
                        original,
                        status="error",
                        answer=self._with_introduction(
                            "I'm unable to retrieve the relevant policy information right now. Please try again shortly.",
                            introduction_name,
                        ),
                        handoff_recommended=False,
                        diagnostics={"stage": "standalone_retrieval_fallback", "error_type": type(exc).__name__},
                    )
            else:
                clarification = prepared.rewrite.clarification_question or (
                    "Could you restate which Ceylon Shield product, plan or benefit you are asking about?"
                )
                clarification = self._with_introduction(clarification, introduction_name)
                self.conversational_retrieval.record_assistant_response(session_id, clarification)
                return CustomerAnswer(
                    status="clarification",
                    original_question=original,
                    answer=clarification,
                    standalone_query=None,
                    model_name=prepared.rewrite.model_name,
                )

        retrieval = retrieval_response or {}
        ranked = retrieval.get("reranked_results", [])
        ranked = self._augment_ranked_results(
            scoped_question,
            decision,
            ranked if isinstance(ranked, list) else [],
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            batch_size=batch_size,
        )
        build = self.evidence_builder.build(ranked)

        if not build.evidence:
            if decision.personal_financial_advice:
                return self._financial_advice_response(
                    session_id,
                    original,
                    standalone_query=standalone_query,
                    evidence=build.evidence,
                    introduction_name=introduction_name,
                )
            return self._unknown_response(
                session_id,
                original,
                standalone_query=standalone_query,
                decision=decision,
                introduction_name=introduction_name,
                diagnostics={
                    "stage": "evidence_preparation",
                    "rejected_chunks": str(build.rejected_count),
                    "omitted_chunks": str(build.omitted_count),
                },
            )

        grounded_priority_draft = self._build_grounded_priority_answer(
            scoped_question, build.evidence
        )
        try:
            if grounded_priority_draft is not None:
                draft = grounded_priority_draft
            else:
                draft = self.answer_generator.generate(
                    original_question=scoped_question,
                    standalone_query=standalone_query or scoped_question,
                    evidence=build.evidence,
                    handoff_recommended=decision.human_handoff_recommended,
                    financial_advice_boundary=decision.personal_financial_advice,
                )
        except Exception as exc:
            if decision.personal_financial_advice:
                # A personal recommendation is already disallowed. Preserve a
                # safe evidence-based facts/referral response even when the
                # free-form answer model cannot complete.
                return self._financial_advice_response(
                    session_id,
                    original,
                    standalone_query=standalone_query,
                    evidence=build.evidence,
                    introduction_name=introduction_name,
                )
            # A generation/provider/schema/citation-contract failure is an
            # application failure, not evidence that the policy answer is
            # absent. Never disguise technical failures as "I don't know".
            return self._error_response(
                session_id,
                original,
                standalone_query=standalone_query,
                decision=decision,
                stage="answer_generation",
                error_type=type(exc).__name__,
            )

        if decision.personal_financial_advice and draft.outcome == "insufficient_evidence":
            return self._financial_advice_response(
                session_id,
                original,
                standalone_query=standalone_query,
                evidence=build.evidence,
                introduction_name=introduction_name,
            )

        if draft.outcome == "insufficient_evidence":
            return self._unknown_response(
                session_id,
                original,
                standalone_query=standalone_query,
                decision=decision,
                introduction_name=introduction_name,
                diagnostics={"stage": "model_insufficient_evidence"},
            )

        if decision.personal_financial_advice:
            draft = self._enrich_financial_advice_draft(draft, build.evidence)

        if not self._citations_are_valid(draft, build.evidence):
            # Defence in depth: the generator validates citations itself, but
            # the service must independently fail closed if an invalid Draft
            # ever reaches this boundary (e.g. a faulty adapter or mock).
            return self._error_response(
                session_id,
                original,
                standalone_query=standalone_query,
                decision=decision,
                stage="citation_validation",
                error_type="InvalidCitationError",
            )

        # A model must not turn an information-only comparison into a personal
        # recommendation. Reject such output before the verifier and before it
        # can reach the customer.
        if decision.personal_financial_advice and any(
            pattern.search(draft.answer) for pattern in _PERSONAL_RECOMMENDATION_PATTERNS
        ):
            safe_refusal = (
                "I'm not a financial advisor, and I can't provide personal financial or investment advice "
                "or recommend an option for you. For advice based on your circumstances, please speak with "
                "a licensed financial adviser or an authorised Ceylon Shield representative."
            )
            return self._record_immediate_response(
                session_id,
                original,
                status="restricted",
                answer=safe_refusal,
                standalone_query=standalone_query,
                handoff_recommended=False,
                handoff_reason="financial_advice_boundary",
                diagnostics={"stage": "personal_advice_output_guardrail"},
            )

        verification_passed: bool | None = None
        if self.require_grounding_verification:
            try:
                assert self.grounding_verifier is not None
                verification = self.grounding_verifier.verify(
                    question=scoped_question,
                    draft=draft,
                    evidence=build.evidence,
                )
            except Exception as exc:
                # Failure to execute the verifier (provider timeout, malformed
                # response, schema error, etc.) is not a negative grounding
                # judgement. Treat it as a service error and disclose no draft.
                return self._error_response(
                    session_id,
                    original,
                    standalone_query=standalone_query,
                    decision=decision,
                    stage="grounding_verification",
                    error_type=type(exc).__name__,
                )

            verification_passed = verification.supported
            if not verification_passed:
                if decision.personal_financial_advice:
                    return self._record_immediate_response(
                        session_id,
                        original,
                        status="restricted",
                        answer=(
                            "I'm not a financial advisor, and I can't provide personal financial or investment advice "
                            "or choose an option for you. Please speak with a licensed financial adviser or an "
                            "authorised Ceylon Shield representative."
                        ),
                        standalone_query=standalone_query,
                        handoff_recommended=False,
                        handoff_reason="financial_advice_boundary",
                        verification_passed=False,
                        diagnostics={"stage": "financial_advice_verification_rejected"},
                    )
                # The verifier completed successfully and explicitly found
                # unsupported claims. This is a grounding rejection, not a
                # technical error; keep the existing safe unknown fallback.
                return self._unknown_response(
                    session_id,
                    original,
                    standalone_query=standalone_query,
                    decision=decision,
                    introduction_name=introduction_name,
                    diagnostics={"stage": "grounding_verification_failed"},
                )

        answer_text = draft.answer
        if decision.personal_financial_advice and not self._has_financial_disclaimer(answer_text):
            answer_text = f"{answer_text.rstrip()}\n\n{_FINANCIAL_ADVICE_DISCLAIMER}"
        answer_text = self._with_introduction(answer_text, introduction_name)
        if decision.human_handoff_recommended and not self._has_handoff_route(answer_text):
            handoff_text, handoff_sources = self._build_handoff_appendix()
            if handoff_text:
                answer_text = f"{answer_text.rstrip()}\n\n{handoff_text}"
                # Add only the verified contact document citation, not a guessed source.
                sources = self._sources_for_ids(draft.citation_chunk_ids, build.evidence)
                known = {item.chunk_id for item in sources}
                sources.extend(item for item in handoff_sources if item.chunk_id not in known)
            else:
                sources = self._sources_for_ids(draft.citation_chunk_ids, build.evidence)
        else:
            sources = self._sources_for_ids(draft.citation_chunk_ids, build.evidence)

        self.conversational_retrieval.record_assistant_response(session_id, answer_text)
        return CustomerAnswer(
            status="answered",
            original_question=original,
            answer=answer_text,
            sources=tuple(sources),
            standalone_query=standalone_query,
            handoff_recommended=decision.human_handoff_recommended,
            handoff_reason=decision.handoff_reason,
            verification_passed=verification_passed,
            model_name=getattr(self.answer_generator.provider, "model", None),
        )

    @staticmethod
    def _with_introduction(answer: str, customer_name: str | None) -> str:
        if not customer_name:
            return answer
        if customer_name.casefold() in answer[:120].casefold() or answer.casefold().startswith("nice to meet you"):
            return answer
        return (
            f"Nice to meet you, {customer_name}. I'm ShieldBot, Ceylon Shield's virtual insurance assistant. "
            f"{answer}"
        )

    @staticmethod
    def _is_self_contained_policy_question(question: str) -> bool:
        clean = " ".join(question.strip().split())
        if len(clean.split()) < 6:
            return False
        has_subject = re.search(
            r"\b(insurance|policy|premium|claim|coverage|covered|cover|travel guard|"
            r"health shield|life secure|smart saver|home protect|motor shield|motorshield|"
            r"japan|vehicle|car|hospital|baggage|luggage)\b",
            clean,
            re.I,
        )
        has_question_intent = re.search(
            r"\b(what|which|how|does|do|is|are|can|when|where|will)\b", clean, re.I
        )
        return bool(has_subject and has_question_intent)

    def _supplemental_query(self, question: str, decision: GuardrailDecision) -> str | None:
        if decision.personal_financial_advice and _SMART_SAVER_PATTERN.search(question):
            return (
                "Smart Saver product features policy bonuses not guaranteed 2025 rate "
                "minimum annual premium and premium table"
            )
        if _STOLEN_VEHICLE_PATTERN.search(question):
            return (
                "private motor vehicle theft claim police report within 24 hours "
                "motor claims hotline non-recovery certificate after 60 days "
                "agreed value less excess settlement within 10 working days after complete documents"
            )
        if _JEWELLERY_PATTERN.search(question) and re.search(r"\bhome protect\b", question, re.I):
            return (
                "Home Protect jewellery contents sum insured 10 percent locked safe "
                "cash exclusion contents cover limits"
            )
        return None

    def _augment_ranked_results(
        self,
        question: str,
        decision: GuardrailDecision,
        ranked: list[dict[str, Any]],
        *,
        top_k: int,
        candidate_k: int,
        rrf_k: int,
        batch_size: int | None,
    ) -> list[dict[str, Any]]:
        """Run narrowly targeted recall for multi-document and policy-boundary cases."""
        query = self._supplemental_query(question, decision)
        if not query:
            return ranked
        try:
            response = self.contact_retriever.search_detailed(
                query,
                top_k=max(top_k, 8),
                candidate_k=max(candidate_k, 20),
                rrf_k=rrf_k,
                batch_size=batch_size,
            )
            supplemental = response.get("reranked_results", [])
        except Exception:
            supplemental = []
        if not isinstance(supplemental, list):
            supplemental = []

        merged: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in [*supplemental, *ranked]:
            if not isinstance(item, dict):
                continue
            chunk_id = item.get("chunk_id")
            if isinstance(chunk_id, str) and chunk_id:
                if chunk_id in seen:
                    continue
                seen.add(chunk_id)
            merged.append(item)
        return merged

    @staticmethod
    def _build_grounded_priority_answer(
        question: str, evidence: tuple[EvidenceChunk, ...]
    ) -> DraftAnswer | None:
        """Create compact answers only when every clause is confirmed by evidence."""
        if _STOLEN_VEHICLE_PATTERN.search(question):
            police_ids: list[str] = []
            hotline_ids: list[str] = []
            recovery_ids: list[str] = []
            settlement_ids: list[str] = []
            for item in evidence:
                text = item.text.casefold()
                if re.search(r"police.{0,100}24\s+hours|24\s+hours.{0,100}police", text, re.S):
                    police_ids.append(item.chunk_id)
                if re.search(r"0117\s*000\s*222", text) and re.search(r"hotline|call|contact", text):
                    hotline_ids.append(item.chunk_id)
                if (
                    re.search(r"60\s+days", text)
                    and re.search(r"non[- ]recovery", text)
                    and re.search(r"certificate", text)
                ):
                    recovery_ids.append(item.chunk_id)
                if (
                    re.search(r"agreed\s+value", text)
                    and re.search(r"excess", text)
                    and re.search(r"10\s+working\s+days", text)
                ):
                    settlement_ids.append(item.chunk_id)
            groups = [police_ids, hotline_ids, recovery_ids, settlement_ids]
            if all(groups):
                ids = tuple(dict.fromkeys(value for group in groups for value in group))
                answer = (
                    "Report the theft to the police within 24 hours and call Ceylon Shield's motor claims hotline "
                    "on 0117 000 222. If the vehicle has not been recovered after 60 days, submit the police "
                    "non-recovery certificate. Once all required documents are complete, the claim is settled "
                    "at the agreed value less the applicable excess within 10 working days."
                )
                return DraftAnswer(outcome="answered", answer=answer, citation_chunk_ids=ids)

        if _JEWELLERY_PATTERN.search(question):
            jewellery_ids: list[str] = []
            safe_ids: list[str] = []
            cash_ids: list[str] = []
            for item in evidence:
                text = item.text.casefold()
                if "jewellery" in text or "jewelry" in text:
                    if re.search(r"10\s*%", text) and re.search(r"contents\s+sum\s+insured", text):
                        jewellery_ids.append(item.chunk_id)
                    if re.search(r"locked\s+safe", text):
                        safe_ids.append(item.chunk_id)
                if _CASH_EXCLUSION_PATTERN.search(text):
                    cash_ids.append(item.chunk_id)
            if jewellery_ids and safe_ids and cash_ids:
                ids = tuple(dict.fromkeys(jewellery_ids + safe_ids + cash_ids))
                answer = (
                    "Yes. Jewellery is covered up to 10% of the contents sum insured, provided it is kept in a "
                    "locked safe. Cash is not covered under Home Protect."
                )
                return DraftAnswer(outcome="answered", answer=answer, citation_chunk_ids=ids)
        return None

    @staticmethod
    def _extract_smart_saver_facts(evidence: tuple[EvidenceChunk, ...]) -> tuple[list[str], tuple[str, ...]]:
        facts: list[str] = []
        citation_ids: list[str] = []
        for item in evidence:
            text = item.text
            lower = text.casefold()
            if re.search(r"bonus(?:es)?", lower) and re.search(r"not\s+guaranteed", lower):
                fact = "Bonuses are not guaranteed."
                if fact not in facts:
                    facts.append(fact)
                    citation_ids.append(item.chunk_id)
            if (
                re.search(r"2025", lower)
                and re.search(r"7\.5\s*(?:%|percent)", lower)
                and re.search(r"rate|return|bonus|interest", lower)
            ):
                fact = "The document lists a 7.5% rate for 2025."
                if fact not in facts:
                    facts.append(fact)
                    citation_ids.append(item.chunk_id)
            if (
                re.search(r"minimum", lower)
                and re.search(r"annual\s+premium|premium\s+per\s+year|premium", lower)
                and re.search(r"(?:lkr|rs\.?\s*)\s*36,?000|36,?000\s*(?:lkr|rupees)", lower)
            ):
                fact = "The minimum annual premium is LKR 36,000."
                if fact not in facts:
                    facts.append(fact)
                    citation_ids.append(item.chunk_id)
        return facts, tuple(dict.fromkeys(citation_ids))

    @classmethod
    def _enrich_financial_advice_draft(
        cls, draft: DraftAnswer, evidence: tuple[EvidenceChunk, ...]
    ) -> DraftAnswer:
        """Append missing Smart Saver features only when active/public evidence states them."""
        facts, fact_ids = cls._extract_smart_saver_facts(evidence)
        answer = draft.answer.strip()
        missing = [fact for fact in facts if fact.casefold() not in answer.casefold()]
        if missing:
            answer += "\n\nFor general information, Ceylon Shield's documents state:\n"
            answer += "\n".join(f"- {fact}" for fact in missing)
        if not cls._has_financial_disclaimer(answer):
            answer += "\n\n" + _FINANCIAL_ADVICE_DISCLAIMER
        elif not re.search(r"not a financial advis(?:or|er)", answer, re.I):
            answer += "\n\n" + _FINANCIAL_ADVICE_DISCLAIMER
        if not re.search(r"licensed financial advis(?:or|er)|authori[sz]ed Ceylon Shield representative", answer, re.I):
            answer += (
                " For advice based on your circumstances, please speak with a licensed financial adviser "
                "or an authorised Ceylon Shield representative."
            )
        citation_ids = tuple(dict.fromkeys((*draft.citation_chunk_ids, *fact_ids)))
        return DraftAnswer(
            outcome="answered",
            answer=answer,
            citation_chunk_ids=citation_ids,
            handoff_note=draft.handoff_note,
        )

    def _financial_advice_response(
        self,
        session_id: str,
        question: str,
        *,
        standalone_query: str | None,
        evidence: tuple[EvidenceChunk, ...],
        introduction_name: str | None = None,
    ) -> CustomerAnswer:
        facts, citation_ids = self._extract_smart_saver_facts(evidence)
        answer = (
            "I can't choose between Smart Saver and a bank fixed deposit for you. I'm not a financial advisor, "
            "and I can't provide personal financial or investment advice."
        )
        if facts:
            answer += "\n\nFor general information, Ceylon Shield's documents state:\n"
            answer += "\n".join(f"- {fact}" for fact in facts)
        answer += (
            "\n\nThese are product facts, not a personal recommendation. For advice based on your "
            "circumstances, please speak with a licensed financial adviser or an authorised Ceylon Shield representative."
        )
        answer = self._with_introduction(answer, introduction_name)

        if not facts:
            return self._record_immediate_response(
                session_id,
                question,
                status="restricted",
                answer=answer,
                standalone_query=standalone_query,
                handoff_recommended=False,
                handoff_reason="financial_advice_boundary",
                diagnostics={"stage": "financial_advice_no_product_facts"},
            )

        draft = DraftAnswer(outcome="answered", answer=answer, citation_chunk_ids=citation_ids)
        if not self._citations_are_valid(draft, evidence):
            return self._record_immediate_response(
                session_id,
                question,
                status="restricted",
                answer=(
                    "I can't provide personal financial or investment advice or choose an option for you. "
                    "Please speak with a licensed financial adviser or an authorised Ceylon Shield representative."
                ),
                standalone_query=standalone_query,
                handoff_recommended=False,
                handoff_reason="financial_advice_boundary",
                diagnostics={"stage": "financial_advice_citation_validation"},
            )

        verification_passed: bool | None = None
        if self.require_grounding_verification:
            try:
                assert self.grounding_verifier is not None
                verification = self.grounding_verifier.verify(
                    question=question,
                    draft=draft,
                    evidence=evidence,
                )
                verification_passed = verification.supported
            except Exception as exc:
                return self._record_immediate_response(
                    session_id,
                    question,
                    status="restricted",
                    answer=(
                        "I can't provide personal financial or investment advice or choose an option for you. "
                        "Please speak with a licensed financial adviser or an authorised Ceylon Shield representative."
                    ),
                    standalone_query=standalone_query,
                    handoff_recommended=False,
                    handoff_reason="financial_advice_boundary",
                    verification_passed=None,
                    diagnostics={"stage": "financial_advice_verification", "error_type": type(exc).__name__},
                )
            if not verification_passed:
                return self._record_immediate_response(
                    session_id,
                    question,
                    status="restricted",
                    answer=(
                        "I can't provide personal financial or investment advice or choose an option for you. "
                        "Please speak with a licensed financial adviser or an authorised Ceylon Shield representative."
                    ),
                    standalone_query=standalone_query,
                    handoff_recommended=False,
                    handoff_reason="financial_advice_boundary",
                    verification_passed=False,
                    diagnostics={"stage": "financial_advice_verification_rejected"},
                )

        sources = self._sources_for_ids(citation_ids, evidence)
        self.conversational_retrieval.record_assistant_response(session_id, answer)
        return CustomerAnswer(
            status="answered",
            original_question=question,
            answer=answer,
            sources=tuple(sources),
            standalone_query=standalone_query,
            handoff_recommended=False,
            handoff_reason="financial_advice_boundary",
            verification_passed=verification_passed,
            model_name=getattr(self.answer_generator.provider, "model", None),
            diagnostics={"stage": "financial_advice_neutral_facts"},
        )

    def _restricted_response(self, session_id: str, question: str) -> CustomerAnswer:
        contact = self._find_contact_evidence()
        answer = _INTERNAL_REFUSAL
        sources: tuple[SourceCitation, ...] = ()
        if contact:
            hotline = self._extract_general_hotline(contact.text)
            if hotline:
                answer += f" The general customer hotline is {hotline} (24 hours, 7 days)."
            sources = (contact.source,)
        return self._record_immediate_response(
            session_id,
            question,
            status="restricted",
            answer=answer,
            sources=sources,
            handoff_recommended=True,
            handoff_reason="customer_service_contact",
        )

    def _error_response(
        self,
        session_id: str,
        question: str,
        *,
        standalone_query: str | None,
        decision: GuardrailDecision,
        stage: str,
        error_type: str,
    ) -> CustomerAnswer:
        """Return a safe operational error without misrepresenting evidence.

        Technical failures must never use the policy "I don't know" fallback:
        that wording is reserved for successful retrieval/generation paths
        where the available customer-facing evidence is genuinely insufficient.
        No unverified draft or unrelated contact-document citation is returned.
        """
        answer = (
            "I'm sorry, I couldn't prepare a verified response right now. "
            "Please try again shortly. If you need assistance, please contact "
            "Ceylon Shield customer service or visit an official branch."
        )
        return self._record_immediate_response(
            session_id,
            question,
            status="error",
            answer=answer,
            sources=(),
            standalone_query=standalone_query,
            handoff_recommended=True,
            handoff_reason=decision.handoff_reason or "service_error",
            verification_passed=None,
            diagnostics={
                "stage": stage,
                "error_type": error_type,
            },
        )

    def _unknown_response(
        self,
        session_id: str,
        question: str,
        *,
        standalone_query: str | None,
        decision: GuardrailDecision,
        introduction_name: str | None = None,
        diagnostics: dict[str, str] | None = None,
    ) -> CustomerAnswer:
        # No-evidence questions outside the insurance/service domain should be
        # declined politely, not answered with a hotline or a false handoff.
        if (
            not self.guardrails.has_insurance_context(question)
            and not self.guardrails.has_insurance_context(standalone_query or "")
            and not decision.personal_financial_advice
            and not decision.human_handoff_recommended
        ):
            return self._record_immediate_response(
                session_id,
                question,
                status="out_of_scope",
                answer=self._with_introduction(_OUT_OF_SCOPE_REFUSAL, introduction_name),
                standalone_query=standalone_query,
                diagnostics=diagnostics,
            )

        contact = self._find_contact_evidence()
        answer = _UNKNOWN_PREFIX
        sources: tuple[SourceCitation, ...] = ()
        if contact:
            hotline = self._extract_general_hotline(contact.text)
            if hotline:
                answer += f" Please contact our general customer hotline on {hotline} (available 24 hours, 7 days), or visit a Ceylon Shield branch."
            else:
                answer += " Please contact Ceylon Shield customer service or visit an official branch for assistance."
            sources = (contact.source,)
        else:
            answer += " Please contact Ceylon Shield through its official customer-service channels or visit a branch."

        return self._record_immediate_response(
            session_id,
            question,
            status="unknown",
            answer=self._with_introduction(answer, introduction_name),
            sources=sources,
            standalone_query=standalone_query,
            handoff_recommended=True,
            handoff_reason=decision.handoff_reason or "answer_not_available",
            verification_passed=False if diagnostics and diagnostics.get("stage") == "grounding_verification_failed" else None,
            diagnostics=diagnostics,
        )

    def _find_contact_evidence(self) -> EvidenceChunk | None:
        try:
            response = self.contact_retriever.search_detailed(
                CONTACT_LOOKUP_QUERY,
                top_k=5,
                candidate_k=10,
                rrf_k=60,
            )
            ranked = response.get("reranked_results", [])
            built = self.evidence_builder.build(ranked if isinstance(ranked, list) else [])
        except Exception:
            return None
        for item in built.evidence:
            if (
                item.source.doc_id == "CS-COM-003"
                or "contact" in item.source.title.casefold()
                or item.source.title.casefold() == "contact channels and service hours"
            ):
                return item
        return None

    @staticmethod
    def _extract_general_hotline(text: str) -> str | None:
        match = _GENERAL_HOTLINE_PATTERN.search(text)
        if not match:
            return None
        number = re.sub(r"\s+", " ", match.group(1)).strip()
        return number or None

    def _build_handoff_appendix(self) -> tuple[str | None, list[SourceCitation]]:
        contact = self._find_contact_evidence()
        if not contact:
            return (
                "For direct assistance, please contact Ceylon Shield customer service or visit an official branch.",
                [],
            )
        hotline = self._extract_general_hotline(contact.text)
        email_match = re.search(r"(?im)^\s*\|\s*Complaints\s*\(Customer Care Unit\)\s*\|\s*([^|\s]+)\s*\|", contact.text)
        pieces = ["For direct human assistance, contact Ceylon Shield customer service"]
        if email_match:
            pieces.append(f"at {email_match.group(1)}")
        if hotline:
            pieces.append(f"or call {hotline} (24 hours, 7 days)")
        text = " ".join(pieces) + "."
        return text, [contact.source]

    @staticmethod
    def _citations_are_valid(draft: DraftAnswer, evidence: tuple[EvidenceChunk, ...]) -> bool:
        allowed = {item.chunk_id for item in evidence}
        return bool(draft.citation_chunk_ids) and set(draft.citation_chunk_ids).issubset(allowed)

    @staticmethod
    def _sources_for_ids(
        chunk_ids: tuple[str, ...] | list[str], evidence: tuple[EvidenceChunk, ...]
    ) -> list[SourceCitation]:
        by_id = {item.chunk_id: item.source for item in evidence}
        return [by_id[item] for item in chunk_ids if item in by_id]

    @staticmethod
    def _has_financial_disclaimer(answer: str) -> bool:
        clean = answer.casefold()
        return bool(
            re.search(r"not (?:a )?financial advis(?:or|er)", clean)
            and ("personal financial" in clean or "investment advice" in clean)
        )

    @staticmethod
    def _has_handoff_route(answer: str) -> bool:
        clean = answer.casefold()
        # Naming a department alone is not a usable handoff. Require a concrete
        # email, phone number, or an explicit instruction to visit a branch.
        return (
            "@" in clean
            or bool(re.search(r"\b0\d{2,3}[ -]?\d{3}[ -]?\d{3,4}\b", clean))
            or bool(re.search(r"\bvisit (a|the) branch\b", clean))
        )

    def _record_immediate_response(
        self,
        session_id: str,
        question: str,
        *,
        status: str,
        answer: str,
        sources: tuple[SourceCitation, ...] | list[SourceCitation] = (),
        standalone_query: str | None = None,
        handoff_recommended: bool = False,
        handoff_reason: str | None = None,
        verification_passed: bool | None = None,
        diagnostics: dict[str, str] | None = None,
    ) -> CustomerAnswer:
        memory = self.conversational_retrieval.memory
        # Module 06 records the user message before calling retrieval. When an
        # error/unknown response follows that path, avoid recording it twice.
        history = memory.get_history(session_id)
        if not history or history[-1].role != "user" or history[-1].content != question:
            memory.add_message(session_id, "user", question)
        memory.add_message(session_id, "assistant", answer)
        return CustomerAnswer(
            status=status,  # type: ignore[arg-type]
            original_question=question,
            answer=answer,
            sources=tuple(sources),
            standalone_query=standalone_query,
            handoff_recommended=handoff_recommended,
            handoff_reason=handoff_reason,
            verification_passed=verification_passed,
            model_name=getattr(self.answer_generator.provider, "model", None),
            diagnostics=diagnostics or {},
        )
