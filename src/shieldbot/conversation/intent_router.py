"""High-precision routing for simple social and conversational turns.

The router only consumes short, standalone conversational messages. It does
not classify insurance questions, infer policy intent, or make coverage
judgments; substantive messages continue through the existing RAG pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal


ConversationIntentName = Literal[
    "greeting",
    "introduction",
    "gratitude",
    "farewell",
    "small_talk",
    "identity",
    "capabilities",
    "help_request",
    "acknowledgement",
]


@dataclass(frozen=True)
class ConversationIntent:
    """A high-confidence, non-policy conversational intent and reply."""

    name: ConversationIntentName
    response: str
    customer_name: str | None = None


_GREETING = (
    r"(?:hi|hello|hey|greetings)(?:\s+there)?"
    r"|good\s+(?:morning|afternoon|evening)"
)
_INTRODUCTION_PATTERN = re.compile(
    rf"^(?:(?:{_GREETING})[\s,!.:-]*)?"
    r"(?:i\s+am|i'm|my\s+name\s+is|my\s+name['’]s|call\s+me)\s+"
    r"(?P<name>[A-Za-z][A-Za-z'’\-]{0,30}(?:\s+[A-Za-z][A-Za-z'’\-]{0,30}){0,2})"
    r"[\s.!?]*$",
    re.IGNORECASE,
)
_MIXED_INTRODUCTION_PATTERN = re.compile(
    rf"^(?:(?:{_GREETING})[\s,!.:-]*)?"
    r"(?:i\s+am|i'm|my\s+name\s+is|my\s+name['’]s|call\s+me)\s+"
    r"(?P<name>[A-Za-z][A-Za-z'’\-]{0,30}(?:\s+[A-Za-z][A-Za-z'’\-]{0,30}){0,2})"
    r"(?:\s*[,;:]\s*|\s+(?:and|but)\s+|[.!?]\s+)"
    r"(?P<request>\S.*)$",
    re.IGNORECASE,
)
_GREETING_PATTERN = re.compile(rf"^(?:{_GREETING})[\s,!.?]*$", re.IGNORECASE)
_GRATITUDE_PATTERN = re.compile(
    r"^(?:thanks?(?:\s+(?:a\s+lot|so\s+much))?|thank\s+you(?:\s+so\s+much)?|"
    r"many\s+thanks|much\s+appreciated|i\s+appreciate\s+it)[\s!.?]*$",
    re.IGNORECASE,
)
_FAREWELL_PATTERN = re.compile(
    r"^(?:bye|goodbye|good\s+bye|see\s+you(?:\s+later)?|take\s+care|"
    r"that's\s+all|that\s+is\s+all|have\s+a\s+good\s+day)[\s!.?]*$",
    re.IGNORECASE,
)
_SMALL_TALK_PATTERN = re.compile(
    r"^(?:how\s+are\s+you(?:\s+doing)?|how's\s+it\s+going|how\s+are\s+things|"
    r"hope\s+you\s+are\s+well)[\s,!.?]*$",
    re.IGNORECASE,
)
_IDENTITY_PATTERN = re.compile(
    r"^(?:who\s+are\s+you|what\s+are\s+you|what's\s+your\s+name|"
    r"what\s+is\s+your\s+name)[\s?.!]*$",
    re.IGNORECASE,
)
_CAPABILITIES_PATTERN = re.compile(
    r"^(?:what\s+can\s+you\s+do|what\s+can\s+you\s+help\s+me\s+with|"
    r"how\s+can\s+you\s+help(?:\s+me)?|what\s+do\s+you\s+help\s+with)[\s?.!]*$",
    re.IGNORECASE,
)
_HELP_PATTERN = re.compile(
    r"^(?:help|i\s+need\s+(?:some\s+)?help|i\s+need\s+assistance|"
    r"can\s+you\s+help\s+me|i\s+have\s+a\s+question)[\s?.!]*$",
    re.IGNORECASE,
)
_ACKNOWLEDGEMENT_PATTERN = re.compile(
    r"^(?:ok|okay|alright|all\s+right|got\s+it|understood|sounds\s+good|"
    r"that\s+makes\s+sense)[\s!.?]*$",
    re.IGNORECASE,
)

# Avoid mistaking common sentence openings for a person's name, e.g. "I am
# looking for health insurance" or "I'm a new customer".
_NON_NAME_FIRST_WORDS = {
    "a", "an", "the", "looking", "trying", "interested", "seeking", "new",
    "existing", "currently", "just", "not", "from", "at", "with", "here",
    "going", "travelling", "traveling", "wondering", "calling", "working",
    "having", "need", "want", "searching", "planning", "customer", "insured",
}


class ConversationIntentRouter:
    """Route only clear, stand-alone social messages away from policy retrieval.

    This deterministic router deliberately uses anchored patterns. A message
    such as "Hi, what is my motor excess?" or "Thanks, and what about Gold?"
    is not consumed here and continues into the query rewriter and RAG stack.
    """

    def route(self, message: str) -> ConversationIntent | None:
        if not isinstance(message, str) or not message.strip():
            return None

        clean = " ".join(message.strip().split())

        intro_match = _INTRODUCTION_PATTERN.fullmatch(clean)
        if intro_match:
            name = self._clean_name(intro_match.group("name"))
            if name:
                return ConversationIntent(
                    name="introduction",
                    customer_name=name,
                    response=(
                        f"Nice to meet you, {name}! I'm ShieldBot, Ceylon Shield's virtual insurance assistant. "
                        "I can help with customer-facing information about insurance products, policy terms, "
                        "premiums, claims and customer services. What would you like help with today?"
                    ),
                )

        if _GREETING_PATTERN.fullmatch(clean):
            return ConversationIntent(
                name="greeting",
                response=(
                    "Hello! Welcome to Ceylon Shield. I'm ShieldBot, your virtual insurance assistant. "
                    "I can help with information about insurance products, policy terms, premiums, claims "
                    "and customer services. What would you like help with today?"
                ),
            )

        if _SMALL_TALK_PATTERN.fullmatch(clean):
            return ConversationIntent(
                name="small_talk",
                response=(
                    "I'm doing well, thank you for asking! I'm here to help with Ceylon Shield's "
                    "insurance products and customer services. What can I help you with today?"
                ),
            )

        if _GRATITUDE_PATTERN.fullmatch(clean):
            return ConversationIntent(
                name="gratitude",
                response=(
                    "You're welcome! Is there anything else about Ceylon Shield insurance or customer "
                    "services that I can help you with?"
                ),
            )

        if _FAREWELL_PATTERN.fullmatch(clean):
            return ConversationIntent(
                name="farewell",
                response="Goodbye, and thank you for chatting with Ceylon Shield. Have a good day!",
            )

        if _IDENTITY_PATTERN.fullmatch(clean):
            return ConversationIntent(
                name="identity",
                response=(
                    "I'm ShieldBot, Ceylon Shield's virtual insurance assistant. I provide information "
                    "from the company's customer-facing documents and show the sources used for policy answers."
                ),
            )

        if _CAPABILITIES_PATTERN.fullmatch(clean):
            return ConversationIntent(
                name="capabilities",
                response=(
                    "I can help explain Ceylon Shield's motor, health, life, home and travel insurance, "
                    "including policy benefits, exclusions, waiting periods, premiums, claims and customer-service "
                    "processes. I can also help you find the right section of the relevant policy information. "
                    "I can't make personal financial decisions or approve claims. What would you like to explore?"
                ),
            )

        if _HELP_PATTERN.fullmatch(clean):
            return ConversationIntent(
                name="help_request",
                response=(
                    "Of course. Tell me what you'd like help with. I can assist with Ceylon Shield policy "
                    "information, coverage, premiums, claims or customer services."
                ),
            )

        if _ACKNOWLEDGEMENT_PATTERN.fullmatch(clean):
            return ConversationIntent(
                name="acknowledgement",
                response=(
                    "Great. When you're ready, tell me what you'd like to know about Ceylon Shield insurance "
                    "or customer services."
                ),
            )

        return None

    def extract_introduction_prefix(self, message: str) -> tuple[str, str] | None:
        """Extract a short customer introduction before a substantive request.

        The normal ``route`` method continues to return ``None`` for mixed
        messages so the actual insurance question is never swallowed as small
        talk. The service can use this helper to acknowledge the customer's
        name and still run the request through guardrails and grounded RAG.
        """
        if not isinstance(message, str) or not message.strip():
            return None
        clean = " ".join(message.strip().split())
        match = _MIXED_INTRODUCTION_PATTERN.fullmatch(clean)
        if not match:
            return None
        name = self._clean_name(match.group("name"))
        request = match.group("request").strip()
        if not name or not request:
            return None
        # Avoid treating an incomplete introduction followed by a social
        # fragment as a substantive request; standalone social routing handles
        # the common versions separately.
        if _SMALL_TALK_PATTERN.fullmatch(request):
            return None
        return name, request

    @staticmethod
    def _clean_name(candidate: str) -> str | None:
        name = " ".join(candidate.strip().split()).strip(" .,!?:;")
        if not name or len(name) > 80:
            return None
        tokens = name.split()
        if not tokens or tokens[0].casefold() in _NON_NAME_FIRST_WORDS:
            return None
        if any(token.casefold() in {"insurance", "policy", "premium", "claim", "coverage"} for token in tokens):
            return None
        # Preserve the customer's typed spelling but make an all-lowercase name
        # present naturally in the greeting.
        if name.islower():
            name = " ".join(token.capitalize() for token in tokens)
        return name
