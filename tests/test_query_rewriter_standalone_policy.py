from __future__ import annotations

import unittest

from shieldbot.conversation.query_rewriter import QueryRewriter, _looks_context_dependent


class NoCallProvider:
    model = "no-call"

    def complete_json(self, *, system_prompt, user_prompt):
        raise AssertionError("The standalone question should be passed through without an LLM rewrite.")


class StandalonePolicyQueryTests(unittest.TestCase):
    def test_complete_travel_query_with_local_pronoun_is_standalone(self):
        query = "I am travelling to Japan for 10 days. Which Travel Guard plan do I need and how much is it?"
        self.assertFalse(_looks_context_dependent(query))
        result = QueryRewriter(NoCallProvider()).rewrite(query, [])
        self.assertFalse(result.needs_clarification)
        self.assertEqual(result.standalone_query, query)

    def test_follow_up_fragment_still_needs_history(self):
        query = "What about Platinum?"
        self.assertTrue(_looks_context_dependent(query))
        result = QueryRewriter(NoCallProvider()).rewrite(query, [])
        self.assertTrue(result.needs_clarification)


if __name__ == "__main__":
    unittest.main()
