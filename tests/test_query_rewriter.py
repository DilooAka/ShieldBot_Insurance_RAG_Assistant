import json
import unittest

from shieldbot.conversation import ChatMessage, QueryRewriter


class FakeProvider:
    model = "fake-rewriter"

    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def complete_json(self, *, system_prompt, user_prompt):
        self.calls.append({"system": system_prompt, "user": user_prompt})
        if self.error:
            raise self.error
        return self.response


def payload(query, *, follow_up=True, clarification=False, clarification_question=None):
    return json.dumps({
        "standalone_query": query,
        "is_follow_up": follow_up,
        "needs_clarification": clarification,
        "clarification_question": clarification_question,
    })


class QueryRewriterTests(unittest.TestCase):
    def test_standalone_question_without_history_is_passthrough(self):
        provider = FakeProvider()
        result = QueryRewriter(provider).rewrite(
            "What is the waiting period for Health Shield Plus Gold?", []
        )
        self.assertEqual(result.standalone_query, result.original_question)
        self.assertEqual(result.rewrite_source, "passthrough")
        self.assertEqual(provider.calls, [])

    def test_context_dependent_question_without_history_requests_clarification(self):
        provider = FakeProvider()
        result = QueryRewriter(provider).rewrite("What about Platinum?", [])
        self.assertTrue(result.needs_clarification)
        self.assertIsNone(result.standalone_query)
        self.assertEqual(provider.calls, [])

    def test_standalone_question_with_history_skips_llm(self):
        provider = FakeProvider()
        history = [ChatMessage("user", "What is the Gold plan waiting period?")]
        query = "What is the waiting period for Health Shield Plus Platinum?"
        result = QueryRewriter(provider).rewrite(query, history)
        self.assertEqual(result.standalone_query, query)
        self.assertEqual(provider.calls, [])

    def test_follow_up_is_rewritten_using_history(self):
        provider = FakeProvider(payload(
            "What is the waiting period for pre-existing conditions under Health Shield Plus Platinum?"
        ))
        history = [
            ChatMessage("user", "What is the waiting period for pre-existing conditions under Health Shield Plus Gold?"),
            ChatMessage("assistant", "The Gold plan has a pre-existing condition waiting period."),
        ]
        result = QueryRewriter(provider).rewrite("What about Platinum?", history)
        self.assertTrue(result.is_follow_up)
        self.assertFalse(result.needs_clarification)
        self.assertIn("Platinum", result.standalone_query)
        self.assertEqual(result.rewrite_source, "llm")
        self.assertEqual(result.model_name, "fake-rewriter")
        self.assertEqual(len(provider.calls), 1)
        self.assertIn("Gold", provider.calls[0]["user"])
        self.assertIn("Do NOT answer", provider.calls[0]["system"])

    def test_provider_can_request_clarification(self):
        provider = FakeProvider(payload(
            "", clarification=True,
            clarification_question="Which insurance plan are you referring to?"
        ))
        history = [ChatMessage("user", "Tell me about my policy.")]
        result = QueryRewriter(provider).rewrite("What about that?", history)
        self.assertTrue(result.needs_clarification)
        self.assertEqual(result.clarification_question, "Which insurance plan are you referring to?")

    def test_provider_failure_fails_closed_for_follow_up(self):
        provider = FakeProvider(error=RuntimeError("offline"))
        history = [ChatMessage("user", "What is the Gold plan waiting period?")]
        result = QueryRewriter(provider).rewrite("What about Platinum?", history)
        self.assertTrue(result.needs_clarification)
        self.assertEqual(result.rewrite_source, "fallback")
        self.assertIsNone(result.standalone_query)

    def test_invalid_json_fails_closed(self):
        provider = FakeProvider("not json")
        history = [ChatMessage("user", "What is the Gold plan waiting period?")]
        result = QueryRewriter(provider).rewrite("What about Platinum?", history)
        self.assertTrue(result.needs_clarification)
        self.assertEqual(result.rewrite_source, "fallback")

    def test_missing_schema_field_fails_closed(self):
        provider = FakeProvider('{"standalone_query":"Platinum","is_follow_up":true}')
        history = [ChatMessage("user", "What is the Gold plan waiting period?")]
        result = QueryRewriter(provider).rewrite("What about Platinum?", history)
        self.assertTrue(result.needs_clarification)
        self.assertEqual(result.rewrite_source, "fallback")


    def test_extra_schema_field_fails_closed(self):
        provider = FakeProvider(
            '{"standalone_query":"What about Platinum?",'
            '"is_follow_up":true,"needs_clarification":false,'
            '"clarification_question":null,"unexpected":"value"}'
        )
        history = [ChatMessage("user", "What is the Gold plan waiting period?")]
        result = QueryRewriter(provider).rewrite("What about Platinum?", history)
        self.assertTrue(result.needs_clarification)
        self.assertEqual(result.rewrite_source, "fallback")

    def test_rewriter_rejects_empty_question(self):
        provider = FakeProvider()
        with self.assertRaises(ValueError):
            QueryRewriter(provider).rewrite(" ", [])


if __name__ == "__main__":
    unittest.main()
