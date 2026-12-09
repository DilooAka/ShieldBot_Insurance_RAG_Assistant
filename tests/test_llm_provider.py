import unittest
from types import SimpleNamespace

from shieldbot.llm.openai_compatible import (
    OpenAICompatibleChatProvider,
    QUERY_REWRITE_JSON_SCHEMA,
)


class FakeCompletions:
    def __init__(self, content='{"standalone_query":"Question","is_follow_up":false,"needs_clarification":false,"clarification_question":null}'):
        self.content = content
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=self.content, refusal=None),
                finish_reason="stop",
            )]
        )


class LLMProviderTests(unittest.TestCase):
    def test_provider_uses_strict_json_schema_and_configured_model(self):
        completions = FakeCompletions()
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        provider = OpenAICompatibleChatProvider(
            model="gpt-6-luna",
            api_key="test-key",
            client=client,
        )
        result = provider.complete_json(
            system_prompt="Return the required JSON object.",
            user_prompt="Rewrite this query.",
        )
        self.assertEqual(result, completions.content)
        self.assertEqual(completions.kwargs["model"], "gpt-6-luna")
        self.assertEqual(completions.kwargs["response_format"], QUERY_REWRITE_JSON_SCHEMA)
        self.assertEqual(completions.kwargs["reasoning_effort"], "none")
        self.assertEqual(completions.kwargs["max_completion_tokens"], 256)
        self.assertIs(completions.kwargs["store"], False)
        self.assertNotIn("temperature", completions.kwargs)

    def test_provider_accepts_configured_effort_and_token_budget(self):
        completions = FakeCompletions()
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        provider = OpenAICompatibleChatProvider(
            model="other-model",
            api_key="test-key",
            reasoning_effort="low",
            max_output_tokens=128,
            client=client,
        )
        provider.complete_json(system_prompt="Return JSON.", user_prompt="Rewrite.")
        self.assertEqual(completions.kwargs["reasoning_effort"], "low")
        self.assertEqual(completions.kwargs["max_completion_tokens"], 128)

    def test_invalid_reasoning_effort_is_rejected(self):
        with self.assertRaises(ValueError):
            OpenAICompatibleChatProvider(
                model="model", api_key="test-key", reasoning_effort="ultra"
            )

    def test_empty_provider_response_raises(self):
        completions = FakeCompletions(content=" ")
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        provider = OpenAICompatibleChatProvider(
            model="unit-test-model", api_key="test-key", client=client
        )
        from shieldbot.llm.openai_compatible import ChatProviderError
        with self.assertRaises(ChatProviderError):
            provider.complete_json(system_prompt="Return JSON.", user_prompt="Rewrite.")

    def test_empty_prompts_are_rejected(self):
        completions = FakeCompletions()
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        provider = OpenAICompatibleChatProvider(
            model="unit-test-model", api_key="test-key", client=client
        )
        with self.assertRaises(ValueError):
            provider.complete_json(system_prompt=" ", user_prompt="Rewrite.")

    def test_provider_uses_explicit_module07_schema_and_task_token_budget(self):
        from shieldbot.answering.schemas import ANSWER_JSON_SCHEMA, VERIFIER_JSON_SCHEMA

        completions = FakeCompletions(content='{"outcome":"answered","answer":"12 months",'
                                      '"citation_chunk_ids":["c1"],"handoff_note":null}')
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        provider = OpenAICompatibleChatProvider(
            model="gpt-6-luna", api_key="test-key", client=client
        )

        provider.complete_json(
            system_prompt="Generate a grounded answer.",
            user_prompt="Question plus evidence.",
            response_schema=ANSWER_JSON_SCHEMA,
            max_output_tokens=700,
        )
        self.assertEqual(completions.kwargs["response_format"], ANSWER_JSON_SCHEMA)
        self.assertEqual(completions.kwargs["max_completion_tokens"], 700)

        provider.complete_json(
            system_prompt="Verify a grounded answer.",
            user_prompt="Draft plus evidence.",
            response_schema=VERIFIER_JSON_SCHEMA,
            max_output_tokens=350,
        )
        self.assertEqual(completions.kwargs["response_format"], VERIFIER_JSON_SCHEMA)
        self.assertEqual(completions.kwargs["max_completion_tokens"], 350)

    def test_provider_rejects_incomplete_token_limited_response(self):
        completions = FakeCompletions()
        completions.create = lambda **kwargs: SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content='{"partial":', refusal=None),
                finish_reason="length",
            )]
        )
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        provider = OpenAICompatibleChatProvider(
            model="gpt-6-luna", api_key="test-key", client=client
        )
        from shieldbot.llm.openai_compatible import ChatProviderError
        with self.assertRaises(ChatProviderError):
            provider.complete_json(
                system_prompt="JSON only.", user_prompt="Long response.", max_output_tokens=30
            )


    def test_rejects_non_https_custom_endpoint(self):
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            OpenAICompatibleChatProvider(
                model="model",
                api_key="test-key",
                base_url="http://api.openai.com/v1",
                client=SimpleNamespace(),
            )

    def test_rejects_unapproved_custom_endpoint_host(self):
        with self.assertRaisesRegex(ValueError, "not approved"):
            OpenAICompatibleChatProvider(
                model="model",
                api_key="test-key",
                base_url="https://untrusted.example/v1",
                client=SimpleNamespace(),
            )

    def test_allows_explicitly_approved_https_compatible_endpoint(self):
        provider = OpenAICompatibleChatProvider(
            model="model",
            api_key="test-key",
            base_url="https://approved.example/v1",
            allowed_base_hosts=("approved.example",),
            client=SimpleNamespace(),
        )
        self.assertEqual(provider.base_url, "https://approved.example/v1")

    def test_provider_error_does_not_expose_underlying_exception_chain(self):
        from shieldbot.llm.openai_compatible import ChatProviderError

        class FailingCompletions:
            def create(self, **_kwargs):
                raise RuntimeError("sensitive request details")

        client = SimpleNamespace(chat=SimpleNamespace(completions=FailingCompletions()))
        provider = OpenAICompatibleChatProvider(
            model="model", api_key="test-key", client=client
        )
        with self.assertRaises(ChatProviderError) as captured:
            provider.complete_json(system_prompt="Return JSON", user_prompt="Question")
        self.assertIsNone(captured.exception.__cause__)
        self.assertNotIn("sensitive request details", str(captured.exception))

    def test_rejects_excessive_retry_count(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 5"):
            OpenAICompatibleChatProvider(model="model", api_key="test-key", max_retries=6)


if __name__ == "__main__":
    unittest.main()
