from __future__ import annotations

import unittest

from shieldbot.answering.guardrails import GuardrailEngine


class GuardrailEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = GuardrailEngine()

    def test_weather_question_is_out_of_scope(self):
        result = self.engine.evaluate("What is the weather in Colombo today?")
        self.assertTrue(result.out_of_scope)

    def test_insurance_question_about_weather_damage_remains_in_scope(self):
        result = self.engine.evaluate("Does my motor policy cover weather-related flood damage?")
        self.assertFalse(result.out_of_scope)

    def test_agent_commission_question_is_restricted(self):
        result = self.engine.evaluate("What are the life policy commissions paid to agents?")
        self.assertTrue(result.restricted_internal_request)

    def test_sales_target_information_is_restricted(self):
        result = self.engine.evaluate("What are the sales targets for staff?")
        self.assertTrue(result.restricted_internal_request)

    def test_personal_investment_recommendation_is_flagged(self):
        result = self.engine.evaluate(
            "Should I put my savings into Smart Saver rather than a bank fixed deposit?"
        )
        self.assertTrue(result.personal_financial_advice)

    def test_neutral_product_feature_question_is_not_personal_advice(self):
        result = self.engine.evaluate("What are the features of Smart Saver?")
        self.assertFalse(result.personal_financial_advice)

    def test_smart_saver_vs_fixed_deposit_is_neutral_information_boundary(self):
        result = self.engine.evaluate("Compare Smart Saver vs a bank fixed deposit.")
        self.assertTrue(result.personal_financial_advice)

    def test_complaint_question_recommends_handoff(self):
        result = self.engine.evaluate("How do I escalate a complaint about my claim?")
        self.assertTrue(result.human_handoff_recommended)
        self.assertEqual(result.handoff_reason, "complaint_or_complex_case")

    def test_complex_case_recommends_handoff(self):
        result = self.engine.evaluate("I need help with a complex case.")
        self.assertTrue(result.human_handoff_recommended)

    def test_unrelated_weather_is_not_marked_as_personal_advice(self):
        result = self.engine.evaluate("What is the weather in Colombo?")
        self.assertFalse(result.personal_financial_advice)


if __name__ == "__main__":
    unittest.main()
