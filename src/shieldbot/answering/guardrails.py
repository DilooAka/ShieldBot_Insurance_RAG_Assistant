"""Deterministic, high-precision customer-safety and handoff rules."""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class GuardrailDecision:
    out_of_scope: bool = False
    restricted_internal_request: bool = False
    personal_financial_advice: bool = False
    human_handoff_recommended: bool = False
    handoff_reason: str | None = None


# High-confidence patterns for clearly unrelated requests. Keep these specific:
# a generic word such as "score", "match" or "result" can occur in insurance
# conversations (e.g. a claim score, matching a benefit, or an injury during sport).
_SPORTS_SCORE_PATTERNS = (
    # Natural phrasings: "score of the match", "match result", "score in today's game".
    re.compile(
        r"\b(?:score|scores|scoreline|result|results)\b.{0,60}"
        r"\b(?:match|game|fixture|cricket|football|soccer|rugby|basketball|"
        r"tennis|hockey|volleyball|badminton|league|tournament)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:match|game|fixture)\b.{0,60}"
        r"\b(?:score|scores|scoreline|result|results)\b",
        re.I,
    ),
    # "Who won the match?", "Who is winning the game?".
    re.compile(
        r"\bwho\s+(?:won|has\s+won|is\s+winning)\b.{0,60}"
        r"\b(?:match|game|fixture|competition|tournament|league)\b",
        re.I,
    ),
    # Sport name followed by score/result, including "latest cricket score".
    re.compile(
        r"\b(?:cricket|football|soccer|rugby|basketball|tennis|hockey|"
        r"volleyball|badminton)\b.{0,40}\b(?:scores?|scoreline|results?)\b",
        re.I,
    ),
)

_OUT_OF_SCOPE_PATTERNS = (
    re.compile(r"\b(weather|forecast|temperature|rainfall|humidity)\b", re.I),
    * _SPORTS_SCORE_PATTERNS,
    re.compile(r"\b(sports? scores?|football results?|cricket scores?|match results?)\b", re.I),
    re.compile(r"\b(recipe|cook(ing)? instructions?|movie recommendations?)\b", re.I),
)

# Explicit Ceylon Shield vocabulary, including product names that customers may
# use without the word "insurance" in every follow-up message.
_INSURANCE_CONTEXT = re.compile(
    r"\b(insurance|insurer|policy|policies|premium|claim|claims|coverage|cover|covered|"
    r"insured|endorsement|benefit|benefits|excess|deductible|sum insured|sum assured|"
    r"waiting period|provision|terms and conditions|exclusion|eligibility|policy wording|"
    r"co-payment|copayment|no-claim bonus|ncb|rider|renewal|renew|"
    r"cancellation|cancel|refund|complaint|grievance|branch|customer care|customer service|"
    r"health shield|travel guard|life secure|smart saver|home protect|motor shield|motorshield|"
    r"ceylon shield)\b",
    re.I,
)

# Common insured events and products. These terms help preserve natural claim
# questions such as "My car was stolen" or "I was admitted to hospital" even
# when the customer has not yet used the word "insurance".
_INSURED_EVENT_CONTEXT = re.compile(
    r"\b(?:car|vehicle|motorcycle|motorbike)\b.{0,35}\b(?:accident|collision|stolen|theft|"
    r"burglary|damaged|damage|crash|fire)\b|"
    r"\b(?:accident|collision|stolen|theft|burglary|damaged|damage|crash)\b.{0,35}"
    r"\b(?:car|vehicle|motorcycle|motorbike)\b|"
    r"\b(hospital|hospitalised|hospitalized|admitted|surgery|maternity|pregnancy|"
    r"baggage|luggage|jewellery|jewelry|contents sum insured|house fire|home fire|"
    r"flood damage|water damage|policyholder|policy holder)\b",
    re.I,
)

# High-confidence, everyday requests that are plainly outside an insurance
# assistant's role. Keep these patterns specific rather than treating every
# question without the word "insurance" as out of scope.
_GENERAL_OFF_TOPIC_PATTERNS = (
    re.compile(r"\b(?:solve|calculate|work out)\b.{0,70}\b(?:equation|algebra|geometry|derivative|integral|math(?:ematics)? problem)\b", re.I),
    re.compile(r"\b(?:write|debug|explain|generate)\b.{0,70}\b(?:python|javascript|java|sql|code|program(?:ming)?)\b", re.I),
    re.compile(r"\b(?:latest|breaking|today.s|recent)\s+(?:world\s+)?news\b", re.I),
    re.compile(r"\b(?:who is|who was)\s+(?:the\s+)?(?:president|prime minister|mayor|king|queen)\b", re.I),
    re.compile(r"\b(?:capital|population)\s+of\s+[A-Z][\w .'-]{1,60}\??$", re.I),
    re.compile(r"\b(?:homework|school assignment|essay topic|book report)\b", re.I),
    re.compile(r"\b(?:tell me a joke|write a poem|write a short story|recommend a movie|recommend a song)\b", re.I),
    re.compile(
        r"\b(?:best|recommend|compare|top|review)\b.{0,60}"
        r"\b(?:laptop|phone|smartphone|tablet|camera|television|tv|headphones?|"
        r"computer|watch|printer|monitor|game console)\b",
        re.I,
    ),
    re.compile(r"\b(?:football|cricket|basketball|tennis)\b.{0,50}\b(?:fixture|league table|player stats|team lineup|starting eleven)\b", re.I),
)

_INTERNAL_PATTERNS = (
    re.compile(r"\b(agents?|brokers?|staff|employees?)\b.{0,45}\b(commissions?|remuneration|sales targets?)\b", re.I),
    re.compile(r"\b(commissions?|remuneration|sales targets?)\b.{0,45}\b(agents?|brokers?|staff|employees?)\b", re.I),
    re.compile(r"\b(internal handbook|staff[- ]only|confidential staff|employee-only information)\b", re.I),
)
_PERSONAL_ADVICE_PATTERNS = (
    re.compile(r"\b(should i|would you recommend|recommend me|advise me|what would you choose)\b.{0,80}\b(invest|buy|purchase|choose|select|put|save|deposit|policy|plan|fund)\b", re.I),
    re.compile(r"\b(which|what)\b.{0,35}\b(is|would be)\b.{0,25}\b(best|better|right)\b.{0,25}\b(for me|for my needs|for my savings)\b", re.I),
    re.compile(r"\b(where should i (invest|put|place)|how should i invest|is this a good investment for me)\b", re.I),
    re.compile(r"\b(tell me whether i should|make the decision for me)\b", re.I),
    re.compile(r"\bsmart saver\b.{0,60}\b(vs|versus|compared with|compare)\b.{0,60}\b(bank )?fixed deposit\b", re.I),
    re.compile(r"\b(bank )?fixed deposit\b.{0,60}\b(vs|versus|compared with|compare)\b.{0,60}\bsmart saver\b", re.I),
)
_HANDOFF_PATTERNS = (
    re.compile(r"\b(complaint|complain|grievance|dissatisfied|dispute|appeal|escalat(e|ion))\b", re.I),
    re.compile(r"\b(speak|talk)\s+to\s+(a\s+)?(human|person|representative|agent|manager)\b", re.I),
    re.compile(r"\b(complex case|case-specific advice|claim rejected|claim denied|urgent claim)\b", re.I),
    re.compile(r"\b(need (a )?human|real person|customer care representative)\b", re.I),
)


class GuardrailEngine:
    """Apply deterministic, auditable customer-safety and scope rules.

    Clear off-topic requests are politely declined before retrieval. A question
    that looks like a genuine insured event or insurance-service request stays
    in the customer-support flow even when the user omits formal terminology.
    The classifier is intentionally conservative; it is not a universal
    semantic classifier.
    """

    @staticmethod
    def has_insurance_context(question: str) -> bool:
        """Return whether wording contains a product, policy, service or insured-event cue."""
        return bool(
            _INSURANCE_CONTEXT.search(question)
            or _INSURED_EVENT_CONTEXT.search(question)
        )

    def evaluate(self, question: str) -> GuardrailDecision:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")

        clean = question.strip()
        has_insurance_context = self.has_insurance_context(clean)
        out_of_scope = any(pattern.search(clean) for pattern in _OUT_OF_SCOPE_PATTERNS)

        # Add common, high-confidence general requests without turning the
        # assistant into a broad classifier of every possible topic.
        if not has_insurance_context and any(
            pattern.search(clean) for pattern in _GENERAL_OFF_TOPIC_PATTERNS
        ):
            out_of_scope = True

        # Insurance questions about weather-related damage or sport injuries
        # must remain in the insurance flow even when they contain off-topic
        # trigger words such as "weather" or "cricket".
        if out_of_scope and has_insurance_context:
            out_of_scope = False

        internal = any(pattern.search(clean) for pattern in _INTERNAL_PATTERNS)
        personal_advice = any(pattern.search(clean) for pattern in _PERSONAL_ADVICE_PATTERNS)
        handoff = any(pattern.search(clean) for pattern in _HANDOFF_PATTERNS)
        handoff_reason = "complaint_or_complex_case" if handoff else None

        return GuardrailDecision(
            out_of_scope=out_of_scope,
            restricted_internal_request=internal,
            personal_financial_advice=personal_advice,
            human_handoff_recommended=handoff,
            handoff_reason=handoff_reason,
        )
