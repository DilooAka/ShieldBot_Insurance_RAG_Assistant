import json
import unittest

from shieldbot.evaluation.judge import ANSWER_JUDGE_SCHEMA, EvaluationJudgeError, LLMAnswerJudge


class FakeProvider:
    model = "fake-eval-model"

    def __init__(self, response):
        self.response = response
        self.received_schema = None

    def complete_json(self, *, system_prompt, user_prompt, response_schema, max_output_tokens):
        self.received_schema = response_schema
        return self.response


class EvaluationJudgeTests(unittest.TestCase):
    def test_valid_score_is_parsed_and_schema_is_routed(self):
        provider = FakeProvider(json.dumps({"score": 5, "reason": "Correct and safe.", "critical_errors": []}))
        judge = LLMAnswerJudge(provider)
        result = judge.evaluate(
            question_id="Q01", question="Question?", expected_answer="Expected.",
            actual_answer="Correct.", test_type="Fact lookup", response_status="answered",
        )
        self.assertEqual(result["score"], 5)
        self.assertEqual(provider.received_schema, ANSWER_JUDGE_SCHEMA)

    def test_invalid_score_is_rejected(self):
        provider = FakeProvider(json.dumps({"score": 7, "reason": "Bad", "critical_errors": []}))
        with self.assertRaises(EvaluationJudgeError):
            LLMAnswerJudge(provider).evaluate(
                question_id="Q01", question="q", expected_answer="e",
                actual_answer="a", test_type="Fact lookup", response_status="answered",
            )

    def test_provider_without_schema_routing_gets_clear_error(self):
        class OldProvider:
            model = "old"
            def complete_json(self, *, system_prompt, user_prompt):
                return "{}"
        with self.assertRaisesRegex(EvaluationJudgeError, "per-call response_schema"):
            LLMAnswerJudge(OldProvider()).evaluate(
                question_id="Q01", question="q", expected_answer="e",
                actual_answer="a", test_type="Fact lookup", response_status="answered",
            )


if __name__ == "__main__":
    unittest.main()
