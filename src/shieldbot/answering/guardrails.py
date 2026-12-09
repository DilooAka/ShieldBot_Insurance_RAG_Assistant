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
_INSURANCE_CONTEXT = re.compile(
    r"\b(insurance|insurer|policy|premium|claim|coverage|cover|insured|endorsement|benefit)\b",
    re.I,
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
    """Apply deterministic, auditable rules before answer generation.

    These rules are intentionally high precision. In particular, clear sports
    score/result requests are refused before retrieval. This engine is not a
    universal semantic classifier: ambiguous or unrecognised requests continue
    to evidence retrieval rather than being blocked merely because they omit
    the word "insurance". The grounded answer prompt and verifier provide
    additional protection for requests that reach answer generation.
    """

    def evaluate(self, question: str) -> GuardrailDecision:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")

        clean = question.strip()
        out_of_scope = any(pattern.search(clean) for pattern in _OUT_OF_SCOPE_PATTERNS)
        # Insurance questions about weather-related damage/claims remain in scope.
        if out_of_scope and _INSURANCE_CONTEXT.search(clean):
            out_of_scope = False

        internal = any(pattern.search(clean) for pattern in _INTERNAL_PATTERNS)
        personal_advice = any(pattern.search(clean) for pattern in _PERSONAL_ADVICE_PATTERNS)
        handoff = any(pattern.search(clean) for pattern in _HANDOFF_PATTERNS)
        handoff_reason = None
        if handoff:
            handoff_reason = "complaint_or_complex_case"

        return GuardrailDecision(
            out_of_scope=out_of_scope,
            restricted_internal_request=internal,
            personal_financial_advice=personal_advice,
            human_handoff_recommended=handoff,
            handoff_reason=handoff_reason,
        )
