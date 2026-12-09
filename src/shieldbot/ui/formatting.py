"""Safe presentation helpers for ShieldBot answers and verified citations."""

from __future__ import annotations

from typing import Any, Iterable


def _get(value: Any, name: str, default: str = "") -> str:
    item = getattr(value, name, default)
    if item is None:
        return default
    return str(item).strip()


def _markdown_escape(value: str) -> str:
    """Escape common Markdown control characters in metadata from documents."""
    escaped = value.replace("\\", "\\\\")
    for char in ("`", "*", "_", "[", "]", "|", "<", ">"):
        escaped = escaped.replace(char, "\\" + char)
    return " ".join(escaped.split())


def format_customer_answer(response: Any) -> str:
    """Render a final CustomerAnswer with the source title and section.

    The answer itself is already produced by Module 07. This function only
    presents that validated response; it does not generate or modify policy
    content. Gradio's Chatbot is configured with HTML sanitisation enabled.
    """
    answer = _get(response, "answer")
    if not answer:
        answer = "I'm sorry, I couldn't prepare a response. Please contact Ceylon Shield customer service."

    parts = [answer]
    sources: Iterable[Any] = getattr(response, "sources", ()) or ()
    source_items = list(sources)

    if source_items:
        parts.append("**Sources**")
        for index, source in enumerate(source_items, start=1):
            title = _markdown_escape(_get(source, "title", "Source document"))
            section = _markdown_escape(_get(source, "section", "Section not specified"))
            doc_id = _markdown_escape(_get(source, "doc_id", "Not specified"))
            version = _markdown_escape(_get(source, "version", "Not specified"))
            effective_date = _markdown_escape(_get(source, "effective_date", "Not specified"))
            parts.append(
                f"{index}. **{title}**\n"
                f"   - Section: {section}\n"
                f"   - Document ID: `{doc_id}` · Version: `{version}` · Effective: `{effective_date}`"
            )
    else:
        # Social turns and clarifications are not policy answers, so avoid
        # showing a distracting citation disclaimer after a greeting.
        status = _get(response, "status", "")
        if status not in {"conversational", "clarification"}:
            parts.append("*No policy-document citation applies to this response.*")

    if getattr(response, "verification_passed", None) is True:
        parts.append("*Grounding review: passed against the retrieved evidence.*")

    if bool(getattr(response, "handoff_recommended", False)):
        parts.append(
            "**Human assistance may be needed.** Follow the official customer-service route described above."
        )

    return "\n\n".join(parts)
