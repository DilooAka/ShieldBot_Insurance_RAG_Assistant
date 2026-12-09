from __future__ import annotations

import unittest

from shieldbot.conversation.intent_router import ConversationIntentRouter


class ConversationIntentRouterTests(unittest.TestCase):
    def setUp(self):
        self.router = ConversationIntentRouter()

    def test_plain_greeting(self):
        result = self.router.route("Hi")
        self.assertIsNotNone(result)
        self.assertEqual(result.name, "greeting")
        self.assertIn("Welcome to Ceylon Shield", result.response)

    def test_introduction_with_greeting_extracts_name(self):
        result = self.router.route("Hi I am Dinesh")
        self.assertIsNotNone(result)
        self.assertEqual(result.name, "introduction")
        self.assertEqual(result.customer_name, "Dinesh")
        self.assertIn("Nice to meet you, Dinesh", result.response)

    def test_lowercase_introduction_is_presented_naturally(self):
        result = self.router.route("hello, i'm dinesh")
        self.assertIsNotNone(result)
        self.assertEqual(result.customer_name, "Dinesh")

    def test_my_names_introduction_variant(self):
        result = self.router.route("Hello, my name's Dinesh")
        self.assertIsNotNone(result)
        self.assertEqual(result.customer_name, "Dinesh")

    def test_call_me_introduction_variant(self):
        result = self.router.route("Call me Dinesh")
        self.assertIsNotNone(result)
        self.assertEqual(result.customer_name, "Dinesh")

    def test_introduction_without_greeting(self):
        result = self.router.route("My name is Dinesh")
        self.assertIsNotNone(result)
        self.assertEqual(result.name, "introduction")

    def test_thanks_is_handled_naturally(self):
        result = self.router.route("Thank you so much!")
        self.assertIsNotNone(result)
        self.assertEqual(result.name, "gratitude")
        self.assertIn("You're welcome", result.response)

    def test_goodbye_is_handled_naturally(self):
        result = self.router.route("Goodbye")
        self.assertIsNotNone(result)
        self.assertEqual(result.name, "farewell")

    def test_small_talk_how_are_you(self):
        result = self.router.route("How are you?")
        self.assertIsNotNone(result)
        self.assertEqual(result.name, "small_talk")

    def test_identity_question(self):
        result = self.router.route("Who are you?")
        self.assertIsNotNone(result)
        self.assertEqual(result.name, "identity")
        self.assertIn("ShieldBot", result.response)

    def test_capabilities_question(self):
        result = self.router.route("What can you help me with?")
        self.assertIsNotNone(result)
        self.assertEqual(result.name, "capabilities")
        self.assertIn("claims", result.response.casefold())

    def test_generic_help_request_prompts_for_details(self):
        result = self.router.route("I need assistance")
        self.assertIsNotNone(result)
        self.assertEqual(result.name, "help_request")

    def test_acknowledgement_is_handled(self):
        result = self.router.route("Got it")
        self.assertIsNotNone(result)
        self.assertEqual(result.name, "acknowledgement")

    def test_greeting_plus_policy_question_is_not_consumed(self):
        self.assertIsNone(self.router.route("Hi, what is the waiting period for Health Shield Plus?"))

    def test_thanks_plus_follow_up_is_not_consumed(self):
        self.assertIsNone(self.router.route("Thanks, what about Platinum?"))

    def test_statement_of_search_intent_is_not_mistaken_for_name(self):
        self.assertIsNone(self.router.route("I am looking for life insurance"))

    def test_new_customer_statement_is_not_mistaken_for_name(self):
        self.assertIsNone(self.router.route("I am a new customer"))

    def test_out_of_scope_question_with_greeting_is_not_consumed(self):
        self.assertIsNone(self.router.route("Hi, what is the weather in Colombo?"))

    def test_empty_or_non_string_input(self):
        self.assertIsNone(self.router.route("  "))
        self.assertIsNone(self.router.route(None))


if __name__ == "__main__":
    unittest.main()
