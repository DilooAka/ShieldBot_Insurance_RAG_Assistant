from __future__ import annotations

import unittest
from types import SimpleNamespace

from shieldbot.ui.formatting import format_customer_answer


class FormattingTests(unittest.TestCase):
    def test_formats_answer_and_citation_provenance(self):
        response = SimpleNamespace(
            answer="The waiting period is 12 months.",
            sources=(
                SimpleNamespace(
                    title="Health Shield Plus — Policy Terms (2026)",
                    section="4. Waiting Periods",
                    doc_id="CS-HLT-002",
                    version="2026.1",
                    effective_date="2026-01-01",
                ),
            ),
            verification_passed=True,
            handoff_recommended=False,
        )
        rendered = format_customer_answer(response)
        self.assertIn("The waiting period is 12 months.", rendered)
        self.assertIn("**Sources**", rendered)
        self.assertIn("Health Shield Plus", rendered)
        self.assertIn("4. Waiting Periods", rendered)
        self.assertIn("CS-HLT-002", rendered)
        self.assertIn("2026.1", rendered)
        self.assertIn("Grounding review: passed", rendered)

    def test_no_source_message_is_explicit(self):
        response = SimpleNamespace(
            answer="I can help with insurance questions only.",
            sources=(),
            verification_passed=None,
            handoff_recommended=False,
        )
        rendered = format_customer_answer(response)
        self.assertIn("No policy-document citation applies", rendered)

    def test_conversational_reply_does_not_show_a_policy_citation_disclaimer(self):
        response = SimpleNamespace(
            answer="Nice to meet you, Dinesh! I'm ShieldBot. How can I help?",
            status="conversational",
            sources=(),
            verification_passed=None,
            handoff_recommended=False,
        )
        rendered = format_customer_answer(response)
        self.assertIn("Nice to meet you, Dinesh", rendered)
        self.assertNotIn("No policy-document citation applies", rendered)
        self.assertNotIn("**Sources**", rendered)

    def test_handoff_is_not_described_as_completed_transfer(self):
        response = SimpleNamespace(
            answer="Please call customer service.",
            sources=(),
            verification_passed=None,
            handoff_recommended=True,
        )
        rendered = format_customer_answer(response)
        self.assertIn("Human assistance may be needed", rendered)
        self.assertNotIn("transferred", rendered.casefold())

    def test_metadata_markdown_control_characters_are_escaped(self):
        response = SimpleNamespace(
            answer="Answer.",
            sources=(
                SimpleNamespace(
                    title="Policy *Important* <script>",
                    section="A | B `C`",
                    doc_id="CS-001",
                    version="v1",
                    effective_date="2026-01-01",
                ),
            ),
            verification_passed=None,
            handoff_recommended=False,
        )
        rendered = format_customer_answer(response)
        self.assertIn(r"\*Important\*", rendered)
        self.assertIn(r"\<script\>", rendered)
        self.assertIn(r"\|", rendered)
        self.assertIn(r"\`C\`", rendered)


if __name__ == "__main__":
    unittest.main()
