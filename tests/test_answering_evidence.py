from __future__ import annotations

import unittest

from shieldbot.answering.evidence import EvidenceBuilder, evidence_to_payload


def chunk(chunk_id: str = "c1", **updates):
    metadata = {
        "doc_id": "CS-HEALTH-001",
        "title": "Health Shield Plus Policy",
        "version": "2026.1",
        "effective_date": "2026-01-01",
        "status": "active",
        "audience": "public",
        "section_title": "Waiting Periods",
        "section_path_text": "Benefits > Waiting Periods",
        "source_file": "health_policy_2026.md",
    }
    metadata.update(updates)
    return {"chunk_id": chunk_id, "text": "The waiting period is 12 months.", "metadata": metadata}


class EvidenceBuilderTests(unittest.TestCase):
    def test_accepts_active_public_chunk_with_provenance(self):
        result = EvidenceBuilder().build([chunk()])
        self.assertEqual(len(result.evidence), 1)
        self.assertEqual(result.evidence[0].source.title, "Health Shield Plus Policy")
        self.assertEqual(result.evidence[0].source.section, "Benefits > Waiting Periods")

    def test_rejects_internal_chunk(self):
        result = EvidenceBuilder().build([chunk(audience="internal")])
        self.assertEqual(result.evidence, ())
        self.assertEqual(result.rejected_count, 1)

    def test_rejects_superseded_chunk(self):
        result = EvidenceBuilder().build([chunk(status="superseded")])
        self.assertEqual(result.evidence, ())

    def test_fails_closed_when_audience_or_status_is_missing(self):
        missing_audience = chunk()
        missing_audience["metadata"].pop("audience")
        missing_status = chunk("c2")
        missing_status["metadata"].pop("status")
        result = EvidenceBuilder().build([missing_audience, missing_status])
        self.assertEqual(result.evidence, ())
        self.assertEqual(result.rejected_count, 2)

    def test_rejects_chunk_without_citation_provenance(self):
        item = chunk(section_path_text="", section_title="")
        result = EvidenceBuilder().build([item])
        self.assertEqual(result.evidence, ())
        self.assertEqual(result.rejected_count, 1)

    def test_omits_oversized_chunk_without_truncating_it(self):
        item = chunk()
        item["text"] = "x" * 100
        result = EvidenceBuilder(max_chunk_chars=50).build([item])
        self.assertEqual(result.evidence, ())
        self.assertEqual(result.omitted_count, 1)

    def test_deduplicates_chunk_ids(self):
        result = EvidenceBuilder().build([chunk(), chunk()])
        self.assertEqual(len(result.evidence), 1)
        self.assertEqual(result.rejected_count, 1)

    def test_payload_contains_allowlisted_provenance(self):
        item = EvidenceBuilder().build([chunk()]).evidence[0]
        payload = evidence_to_payload([item])[0]
        self.assertEqual(payload["source"]["title"], "Health Shield Plus Policy")
        self.assertEqual(payload["source"]["section"], "Benefits > Waiting Periods")
        self.assertNotIn("audience", payload["source"])
        self.assertIn("evidence_text", payload)


if __name__ == "__main__":
    unittest.main()
