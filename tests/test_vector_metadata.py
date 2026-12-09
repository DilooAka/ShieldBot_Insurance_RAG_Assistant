"""Unit tests for metadata preparation before Chroma storage."""

import unittest

from shieldbot.vectorstore.metadata_utils import to_chroma_metadata


class TestChromaMetadata(unittest.TestCase):
    def test_preserves_supported_scalar_values(self):
        source = {
            "doc_id": "CS-HLT-002",
            "section_level": 2,
            "contains_table": True,
            "character_count": 1200,
            "score": 0.75,
        }
        self.assertEqual(to_chroma_metadata(source), source)

    def test_preserves_string_array_for_section_path(self):
        source = {"section_path": ["Health Shield Plus", "Waiting Periods"]}
        result = to_chroma_metadata(source)
        self.assertEqual(result["section_path"], source["section_path"])

    def test_omits_none_and_empty_arrays(self):
        source = {"not_available": None, "empty": [], "audience": "public"}
        self.assertEqual(to_chroma_metadata(source), {"audience": "public"})

    def test_serializes_nested_values(self):
        source = {"extra": {"edition": 2026}, "mixed": ["text", 3]}
        result = to_chroma_metadata(source)
        self.assertEqual(result["extra"], '{"edition": 2026}')
        self.assertEqual(result["mixed"], '["text", 3]')

    def test_rejects_non_dictionary_input(self):
        with self.assertRaises(TypeError):
            to_chroma_metadata(["not", "a", "dictionary"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
