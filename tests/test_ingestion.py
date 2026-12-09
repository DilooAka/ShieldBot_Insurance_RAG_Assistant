"""Unit tests for ShieldBot's Module 02 ingestion components."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from shieldbot.ingestion.chunker import chunk_document, split_content_blocks, split_markdown_into_sections
from shieldbot.ingestion.metadata import MetadataError, parse_front_matter, validate_metadata
from shieldbot.ingestion.pipeline import run_ingestion


class MetadataTests(unittest.TestCase):
    def test_parse_front_matter_and_normalize_yaml_date(self) -> None:
        raw = """---\ndoc_id: TEST-001\ntitle: Test\neffective_date: 2026-01-01\n---\n# Heading\n\nContent."""
        metadata, body = parse_front_matter(raw)
        self.assertEqual(metadata["effective_date"], "2026-01-01")
        self.assertIn("# Heading", body)

    def test_missing_front_matter_is_rejected(self) -> None:
        with self.assertRaises(MetadataError):
            parse_front_matter("# No metadata\nSome text.")

    def test_required_metadata_validation(self) -> None:
        errors = validate_metadata({"doc_id": "TEST-001", "status": "wrong", "audience": "public"})
        self.assertTrue(any("Missing required metadata field" in error for error in errors))
        self.assertTrue(any("Invalid status" in error for error in errors))


class ChunkingTests(unittest.TestCase):
    def test_table_is_one_atomic_block(self) -> None:
        section_text = "Introductory text.\n\n| Plan | Limit |\n|---|---|\n| Gold | 150000 |\n| Platinum | 250000 |"
        blocks = split_content_blocks(section_text)
        table_blocks = [block for block in blocks if block.block_type == "table"]
        self.assertEqual(len(table_blocks), 1)
        self.assertIn("| Platinum | 250000 |", table_blocks[0].text)

    def test_heading_path_is_preserved(self) -> None:
        markdown = "# Policy\n\nIntro.\n\n## Waiting Periods\n\n12 months.\n\n### Pre-existing Conditions\n\nApplies to existing conditions."
        sections = split_markdown_into_sections(markdown)
        self.assertEqual(sections[1].heading_path, ("Policy", "Waiting Periods"))
        self.assertEqual(sections[2].heading_path, ("Policy", "Waiting Periods", "Pre-existing Conditions"))

    def test_table_chunk_repeats_its_heading_context(self) -> None:
        markdown = "# Health Policy\n\n## Waiting Periods\n\n| Condition | Period |\n|---|---|\n| Pre-existing | 12 months |"
        metadata = {
            "doc_id": "TEST-001",
            "title": "Health Policy",
            "status": "active",
            "audience": "public",
        }
        chunks = chunk_document(
            markdown=markdown,
            document_metadata=metadata,
            source_path="health/test.md",
            document_hash="abc123",
            max_chars=500,
        )
        table_chunks = [chunk for chunk in chunks if chunk.metadata["contains_table"]]
        self.assertEqual(len(table_chunks), 1)
        self.assertIn("Section: Health Policy > Waiting Periods", table_chunks[0].text)
        self.assertIn("| Pre-existing | 12 months |", table_chunks[0].text)

    def test_chunk_ids_are_deterministic(self) -> None:
        kwargs = {
            "markdown": "# Policy\n\nSome policy text.",
            "document_metadata": {"doc_id": "TEST-001", "title": "Policy"},
            "source_path": "policy.md",
            "document_hash": "abc123",
        }
        first = chunk_document(**kwargs)[0].chunk_id
        second = chunk_document(**kwargs)[0].chunk_id
        self.assertEqual(first, second)


class PipelineTests(unittest.TestCase):
    def test_pipeline_keeps_internal_and_superseded_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "kb"
            root.mkdir()
            (root / "public_active.md").write_text(
                "---\ndoc_id: PUB-001\ntitle: Public\nproduct: general\ndoc_type: faq\nversion: '2026.1'\neffective_date: 2026-01-01\nstatus: active\naudience: public\n---\n# Public\n\nPublic content.",
                encoding="utf-8",
            )
            (root / "internal_old.md").write_text(
                "---\ndoc_id: INT-001\ntitle: Internal\nproduct: general\ndoc_type: handbook\nversion: '2025.1'\neffective_date: 2025-01-01\nexpiry_date: 2025-12-31\nstatus: superseded\naudience: internal\n---\n# Internal\n\nInternal content.",
                encoding="utf-8",
            )
            output = Path(temporary) / "output"
            summary = run_ingestion(knowledge_base_path=root, output_dir=output)
            self.assertEqual(summary["documents_ingested"], 2)
            self.assertEqual(summary["status_counts"], {"active": 1, "superseded": 1})
            self.assertEqual(summary["audience_counts"], {"internal": 1, "public": 1})


if __name__ == "__main__":
    unittest.main()
