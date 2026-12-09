"""Customer-facing Gradio Blocks interface for ShieldBot.

The UI delegates all question handling to Module 07. It never retrieves
knowledge itself and never accepts a browser-supplied audience/access filter.
"""

from __future__ import annotations

import logging
from typing import Any
import uuid

import gradio as gr

from .feedback import FeedbackLogger
from .formatting import format_customer_answer

logger = logging.getLogger(__name__)

SHIELDBOT_CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
#shieldbot-shell { max-width: 1100px; margin: 0 auto; }
#shieldbot-header {
    padding: 24px 28px; border-radius: 20px; color: #ffffff;
    background: linear-gradient(120deg, #10243b 0%, #164a70 58%, #117c91 100%);
    box-shadow: 0 12px 28px rgba(16, 36, 59, 0.13);
}
#shieldbot-header h1 { margin: 0 0 7px 0; font-size: 31px; font-weight: 750; }
#shieldbot-header p { margin: 0; color: #e0f1f7; font-size: 14px; }
.shieldbot-mode {
    display: inline-block; padding: 6px 11px; border-radius: 999px;
    background: rgba(220, 246, 250, .15); border: 1px solid rgba(220, 246, 250, .35);
    color: #e8fbff; font-size: 12px; font-weight: 650; letter-spacing: .02em;
    margin-bottom: 10px;
}
#shieldbot-privacy { font-size: 12px; color: #64748b; }
#shieldbot-chat { border: 1px solid #dbe4ec; border-radius: 18px; }
#shieldbot-feedback { min-height: 25px; font-size: 12px; color: #526477; }
footer { display: none !important; }
"""


def build_gradio_theme() -> Any:
    """Create the Gradio 6 theme; Gradio 6 applies it at launch time."""
    return gr.themes.Soft(primary_hue="blue", secondary_hue="cyan", neutral_hue="slate")


def _message_dict(item: Any) -> dict[str, str]:
    if isinstance(item, dict):
        return {
            "role": str(item.get("role", "assistant")),
            "content": str(item.get("content", "")),
        }
    role = getattr(item, "role", "assistant")
    content = getattr(item, "content", "")
    return {"role": str(role), "content": str(content)}


def _source_dict(source: Any) -> dict[str, str]:
    keys = ("title", "section", "doc_id", "version", "effective_date")
    return {
        key: "" if getattr(source, key, None) is None else str(getattr(source, key, ""))
        for key in keys
    }


def _trim_history(
    history: list[dict[str, str]],
    turns: list[dict[str, Any]],
    max_messages: int,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Bound browser transcript size and keep feedback indices aligned."""
    limit = max(2, int(max_messages))
    if limit % 2:
        limit -= 1
    excess = len(history) - limit
    if excess <= 0:
        return history, turns
    if excess % 2:
        excess += 1
    trimmed = history[excess:]
    kept_turns = []
    for turn in turns:
        adjusted = dict(turn)
        new_index = int(adjusted.get("assistant_index", -1)) - excess
        if new_index >= 0:
            adjusted["assistant_index"] = new_index
            kept_turns.append(adjusted)
    return trimmed, kept_turns


def process_chat_turn(
    assistant: Any,
    message: str,
    chat_history: list[Any] | None,
    session_id: str | None,
    turn_records: list[dict[str, Any]] | None,
    *,
    max_question_chars: int = 2000,
    max_history_messages: int = 40,
    top_k: int = 5,
    candidate_k: int = 15,
    rrf_k: int = 60,
    feedback_enabled: bool = True,
) -> tuple[list[dict[str, str]], str, str, list[dict[str, Any]], str]:
    """Pure-ish controller used by Gradio and the offline unit tests."""
    history = [_message_dict(item) for item in (chat_history or [])]
    turns = [dict(item) for item in (turn_records or []) if isinstance(item, dict)]
    session_key = session_id.strip() if isinstance(session_id, str) and session_id.strip() else uuid.uuid4().hex

    if not isinstance(message, str) or not message.strip():
        return history, message if isinstance(message, str) else "", session_key, turns, "Please enter a question."

    question = message.strip()
    if len(question) > max_question_chars:
        return (
            history,
            message,
            session_key,
            turns,
            f"Please keep your question under {max_question_chars:,} characters.",
        )
    if top_k <= 0 or candidate_k < top_k:
        raise ValueError("Require candidate_k >= top_k > 0.")
    if rrf_k < 0:
        raise ValueError("rrf_k cannot be negative.")

    history, turns = _trim_history(history, turns, max_history_messages)
    user_index = len(history)
    try:
        response = assistant.ask(
            session_key,
            question,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
        )
        rendered_answer = format_customer_answer(response)
        answer_text = str(getattr(response, "answer", ""))
        sources = [_source_dict(source) for source in (getattr(response, "sources", ()) or ())]
        status = str(getattr(response, "status", "unknown"))
        verification_passed = getattr(response, "verification_passed", None)
        feedback_notice = (
            "Use the Like/Dislike controls on ShieldBot's response to provide feedback."
            if feedback_enabled
            else "Feedback logging is disabled for this deployment."
        )
    except Exception as exc:
        # Do not write raw exception text or chained provider details to logs.
        logger.error("Unexpected ShieldBot UI request failure (%s).", type(exc).__name__)
        rendered_answer = (
            "I'm sorry, ShieldBot couldn't prepare a response right now. "
            "Please try again shortly or contact Ceylon Shield customer service through an official channel."
        )
        answer_text = rendered_answer
        sources = []
        status = "error"
        verification_passed = None
        feedback_notice = "This response could not be completed."

    history.extend(
        [
            {"role": "user", "content": question},
            {"role": "assistant", "content": rendered_answer},
        ]
    )
    turns.append(
        {
            "assistant_index": user_index + 1,
            "question": question,
            "answer": answer_text,
            "sources": sources,
            "response_status": status,
            "verification_passed": verification_passed,
        }
    )
    return history, "", session_key, turns, feedback_notice


def build_gradio_app(
    assistant: Any,
    feedback_logger: FeedbackLogger,
    *,
    max_question_chars: int = 2000,
    max_history_messages: int = 40,
    top_k: int = 5,
    candidate_k: int = 15,
    rrf_k: int = 60,
) -> Any:
    """Create the Gradio interface around an already-built ShieldBot service."""
    if max_question_chars <= 0:
        raise ValueError("max_question_chars must be greater than zero.")
    if max_history_messages < 2:
        raise ValueError("max_history_messages must be at least two.")
    if top_k <= 0 or candidate_k < top_k:
        raise ValueError("Require candidate_k >= top_k > 0.")
    if rrf_k < 0:
        raise ValueError("rrf_k cannot be negative.")

    with gr.Blocks(
        title="ShieldBot | Ceylon Shield Insurance",
        analytics_enabled=False,
        fill_height=True,
    ) as demo:
        # Stateful components must be created while this Blocks context is active.
        # Creating them before entering the context leaves their IDs out of
        # demo.blocks, causing Gradio's StateHolder to raise KeyError on events.
        # Start without a session key; process_chat_turn creates a unique key
        # on the first interaction. A callable State initializer makes Gradio
        # add an automatic public load dependency, which is unnecessary here.
        session_state = gr.State(value=None, time_to_live=1800)
        turn_state = gr.State(value=[], time_to_live=1800)

        with gr.Column(elem_id="shieldbot-shell", scale=1):
            gr.HTML(
                """<div id="shieldbot-header">
                    <div class="shieldbot-mode">🛡️ CUSTOMER MODE · PUBLIC POLICY INFORMATION</div>
                    <h1>ShieldBot</h1>
                    <p>Your Ceylon Shield insurance assistant. Clear answers, grounded in company documents and shown with their sources.</p>
                </div>"""
            )
            gr.Markdown(
                "Ask about motor, health, life, home or travel insurance, claims and customer services. "
                "ShieldBot uses the latest customer-facing documents available in its knowledge base."
            )
            chatbot = gr.Chatbot(
                value=[],
                label="Conversation",
                height=570,
                layout="bubble",
                render_markdown=True,
                sanitize_html=True,
                feedback_options=("Like", "Dislike") if feedback_logger.enabled else (),
                buttons=["copy", "copy_all"],
                placeholder=(
                    "<div style='text-align:center; padding:24px'>"
                    "<strong>Welcome to ShieldBot</strong><br/>"
                    "Ask a question about a Ceylon Shield policy or service. "
                    "Answers appear here with their source documents."
                    "</div>"
                ),
                elem_id="shieldbot-chat",
            )
            with gr.Row(equal_height=True):
                prompt = gr.Textbox(
                    label="Your question",
                    placeholder="For example: What is the waiting period for pre-existing conditions under Health Shield Plus?",
                    lines=2,
                    max_lines=4,
                    max_length=max_question_chars,
                    scale=8,
                    autofocus=False,
                )
                send_button = gr.Button("Send", variant="primary", scale=1)
            with gr.Row():
                clear_button = gr.Button("New conversation", variant="secondary", size="sm")
                feedback_status = gr.Markdown("", elem_id="shieldbot-feedback")
            feedback_privacy_note = (
                "When you select Like/Dislike, the question, answer and source metadata are saved to a local, size-rotated feedback log; "
                "common email, phone and labeled identifier patterns are masked in the question and answer. "
                if feedback_logger.enabled
                else "Feedback logging is disabled in this deployment. "
            )
            gr.Markdown(
                "**Privacy and accuracy:** Avoid entering payment-card details, passwords or unnecessary personal identifiers. "
                "Recent follow-up context (up to six turns) is held for up to 30 minutes in this app session. "
                "A response is shown only after the answer-generation and grounding-review steps complete. "
                + feedback_privacy_note
                + "ShieldBot does not submit claims or transfer chats to an agent.",
                elem_id="shieldbot-privacy",
            )

        def respond(message: str, history: list[Any], session_key: str, turns: list[dict[str, Any]]):
            return process_chat_turn(
                assistant,
                message,
                history,
                session_key,
                turns,
                max_question_chars=max_question_chars,
                max_history_messages=max_history_messages,
                top_k=top_k,
                candidate_k=candidate_k,
                rrf_k=rrf_k,
                feedback_enabled=feedback_logger.enabled,
            )

        def clear_conversation(session_key: str | None):
            try:
                conversational = getattr(assistant, "conversational_retrieval", None)
                if conversational is not None and isinstance(session_key, str) and session_key.strip():
                    conversational.clear_session(session_key)
            except Exception as exc:
                logger.error("Failed to clear ShieldBot conversation memory (%s).", type(exc).__name__)
            return [], None, [], "A new conversation has started."

        def capture_feedback(
            session_key: str,
            turns: list[dict[str, Any]],
            event_data: gr.LikeData,
        ) -> str:
            if not feedback_logger.enabled:
                return "Feedback logging is disabled for this deployment."
            try:
                raw_index = event_data.index
                message_index = raw_index[0] if isinstance(raw_index, tuple) else int(raw_index)
                clicked = next(
                    (item for item in (turns or []) if int(item.get("assistant_index", -1)) == message_index),
                    None,
                )
                if clicked is None:
                    return "Feedback can be submitted on a ShieldBot answer, not a user message."
                if isinstance(event_data.liked, bool):
                    rating = "helpful" if event_data.liked else "not_helpful"
                else:
                    vote = str(event_data.liked).strip().casefold()
                    if vote in {"like", "liked", "helpful", "upvote", "thumbs up"}:
                        rating = "helpful"
                    elif vote in {"dislike", "disliked", "not helpful", "downvote", "thumbs down"}:
                        rating = "not_helpful"
                    else:
                        return "The feedback selection was not recognised."
                feedback_logger.record_feedback(
                    session_id=session_key,
                    rating=rating,
                    question=str(clicked.get("question", "")),
                    answer=str(clicked.get("answer", "")),
                    sources=clicked.get("sources", []),
                    response_status=str(clicked.get("response_status", "unknown")),
                    verification_passed=clicked.get("verification_passed"),
                )
                return "Thank you. Your feedback has been saved for local review."
            except Exception as exc:
                logger.error("ShieldBot feedback could not be recorded (%s).", type(exc).__name__)
                return "Feedback could not be saved. The conversation is still available."

        submit_outputs = [chatbot, prompt, session_state, turn_state, feedback_status]
        submit_inputs = [prompt, chatbot, session_state, turn_state]
        send_button.click(
            respond,
            inputs=submit_inputs,
            outputs=submit_outputs,
            show_progress="minimal",
            api_visibility="private",
        )
        prompt.submit(
            respond,
            inputs=submit_inputs,
            outputs=submit_outputs,
            show_progress="minimal",
            api_visibility="private",
        )
        clear_button.click(
            clear_conversation,
            inputs=[session_state],
            outputs=[chatbot, session_state, turn_state, feedback_status],
            show_progress="hidden",
            api_visibility="private",
        )
        if feedback_logger.enabled:
            chatbot.like(
                capture_feedback,
                inputs=[session_state, turn_state],
                outputs=[feedback_status],
                show_progress="hidden",
                api_visibility="private",
            )

    return demo
