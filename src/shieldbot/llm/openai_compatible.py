"""OpenAI Chat Completions adapter for structured ShieldBot query rewriting.

The adapter uses the official OpenAI Python SDK. It can be pointed at an
OpenAI-compatible endpoint, but the default project configuration targets the
hosted OpenAI API. Credentials are loaded from environment variables only.
"""

from __future__ import annotations

from typing import Any, Iterable
from urllib.parse import urlsplit
import math


class ChatProviderError(RuntimeError):
    """Raised when the configured chat model cannot return a usable response."""


QUERY_REWRITE_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "shieldbot_query_rewrite",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "standalone_query": {"type": "string"},
                "is_follow_up": {"type": "boolean"},
                "needs_clarification": {"type": "boolean"},
                "clarification_question": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "null"},
                    ]
                },
            },
            "required": [
                "standalone_query",
                "is_follow_up",
                "needs_clarification",
                "clarification_question",
            ],
            "additionalProperties": False,
        },
    },
}


_ALLOWED_REASONING_EFFORTS = {
    "none", "minimal", "low", "medium", "high", "xhigh", "max"
}


class OpenAICompatibleChatProvider:
    """Small provider adapter returning schema-constrained JSON text.

    `gpt-6-luna` is the default recommended model for this bounded rewriting
    task. It supports `reasoning_effort="none"` in Chat Completions. The
    reasoning effort is configurable for other API models available to the
    user's account.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str | None = None,
        timeout_seconds: float = 45.0,
        max_retries: int = 1,
        reasoning_effort: str = "none",
        max_output_tokens: int = 256,
        allowed_base_hosts: Iterable[str] | None = None,
        client: Any | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("api_key must be a non-empty string.")
        if not math.isfinite(float(timeout_seconds)) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a finite number greater than zero.")
        if max_retries < 0 or max_retries > 5:
            raise ValueError("max_retries must be between 0 and 5.")
        if reasoning_effort not in _ALLOWED_REASONING_EFFORTS:
            raise ValueError(
                "reasoning_effort must be one of: "
                + ", ".join(sorted(_ALLOWED_REASONING_EFFORTS))
            )
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be greater than zero.")

        self.model = model.strip()
        self.base_url = base_url.strip() if isinstance(base_url, str) and base_url.strip() else None
        if self.base_url is not None:
            allowed_hosts = {
                str(host).strip().casefold()
                for host in (allowed_base_hosts if allowed_base_hosts is not None else ("api.openai.com",))
                if str(host).strip()
            }
            parsed_url = urlsplit(self.base_url)
            hostname = (parsed_url.hostname or "").casefold()
            if parsed_url.scheme.casefold() != "https":
                raise ValueError("SHIELDBOT_LLM_BASE_URL must use HTTPS.")
            if not hostname or parsed_url.username or parsed_url.password:
                raise ValueError("SHIELDBOT_LLM_BASE_URL must be a valid HTTPS URL without embedded credentials.")
            if parsed_url.query or parsed_url.fragment:
                raise ValueError("SHIELDBOT_LLM_BASE_URL cannot contain a query string or fragment.")
            if hostname not in allowed_hosts:
                raise ValueError(
                    "The configured LLM endpoint host is not approved. Add its exact hostname "
                    "to SHIELDBOT_LLM_ALLOWED_HOSTS only after verifying the provider."
                )
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = int(max_output_tokens)

        if client is not None:
            self.client = client
        else:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - depends on installation
                raise RuntimeError(
                    "The OpenAI Python SDK is required. Install it with: uv add openai"
                ) from exc

            self.client = OpenAI(
                api_key=api_key,
                base_url=self.base_url,
                timeout=timeout_seconds,
                max_retries=max_retries,
            )

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        """Return schema-constrained JSON for the requested task.

        When no schema is supplied, Module 06's query-rewrite schema remains the
        default for backward compatibility. Module 07 passes its own schema for
        answer generation and grounding verification.
        """
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must not be empty.")
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("user_prompt must not be empty.")

        selected_schema = QUERY_REWRITE_JSON_SCHEMA if response_schema is None else response_schema
        if not isinstance(selected_schema, dict) or not selected_schema:
            raise ValueError("response_schema must be a JSON Schema response-format dictionary.")
        token_limit = self.max_output_tokens if max_output_tokens is None else int(max_output_tokens)
        if token_limit <= 0:
            raise ValueError("max_output_tokens must be greater than zero.")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=selected_schema,
                reasoning_effort=self.reasoning_effort,
                max_completion_tokens=token_limit,
                store=False,
            )
        except Exception as exc:  # SDK/provider exceptions vary by endpoint
            # Never include request headers, environment values or key material.
            raise ChatProviderError(
                f"Chat model request failed ({type(exc).__name__}). "
                "Check the configured endpoint, model access, API credentials and usage limits."
            ) from None

        try:
            choice = response.choices[0]
            message = choice.message
            content = message.content
            finish_reason = getattr(choice, "finish_reason", None)
            refusal = getattr(message, "refusal", None)
        except (AttributeError, IndexError, TypeError) as exc:
            raise ChatProviderError(
                "The chat provider returned an empty response structure."
            ) from exc

        if finish_reason == "length":
            raise ChatProviderError(
                f"The chat provider response exceeded the {token_limit}-token output limit."
            )
        if refusal:
            raise ChatProviderError("The chat provider refused the requested output.")
        if not isinstance(content, str) or not content.strip():
            raise ChatProviderError("The chat provider returned empty message content.")
        return content.strip()

    @classmethod
    def from_environment(cls) -> "OpenAICompatibleChatProvider":
        """Create a provider from the ShieldBot .env configuration."""
        try:
            from dotenv import load_dotenv
        except ImportError as exc:  # pragma: no cover - depends on installation
            raise RuntimeError(
                "python-dotenv is required to load .env. Install it with: uv add python-dotenv"
            ) from exc

        import os

        load_dotenv()
        model = os.getenv("SHIELDBOT_LLM_MODEL", "gpt-6-luna").strip()
        base_url = os.getenv("SHIELDBOT_LLM_BASE_URL", "https://api.openai.com/v1").strip()
        allowed_hosts = tuple(
            host.strip()
            for host in os.getenv("SHIELDBOT_LLM_ALLOWED_HOSTS", "api.openai.com").split(",")
            if host.strip()
        )
        api_key = os.getenv("SHIELDBOT_LLM_API_KEY", "").strip()
        if not api_key:
            api_key = os.getenv("OPENAI_API_KEY", "").strip()

        if not model:
            raise RuntimeError("SHIELDBOT_LLM_MODEL is empty. Set it in the project .env file.")
        if not api_key:
            raise RuntimeError(
                "No OpenAI API key is configured. Set SHIELDBOT_LLM_API_KEY or OPENAI_API_KEY in .env."
            )

        timeout = float(os.getenv("SHIELDBOT_LLM_TIMEOUT_SECONDS", "45"))
        retries = int(os.getenv("SHIELDBOT_LLM_MAX_RETRIES", "1"))
        reasoning_effort = os.getenv("SHIELDBOT_LLM_REASONING_EFFORT", "none").strip().lower()
        max_output_tokens = int(os.getenv("SHIELDBOT_LLM_MAX_OUTPUT_TOKENS", "256"))

        return cls(
            model=model,
            api_key=api_key,
            base_url=base_url or None,
            timeout_seconds=timeout,
            max_retries=retries,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            allowed_base_hosts=allowed_hosts,
        )
