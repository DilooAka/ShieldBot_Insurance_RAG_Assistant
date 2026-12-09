"""BM25 keyword retrieval over ShieldBot's structured JSONL chunks."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable


_TOKEN_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Normalize text and split it into lowercase Unicode word/number tokens.

    Punctuation is treated as a boundary, so forms such as ``pre-existing``
    become ``pre``, ``existing`` and ``LKR 8,000,000`` retains its numeric
    components. We intentionally do not remove stop words: short policy
    phrases and negations such as "not covered" can be important.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return _TOKEN_PATTERN.findall(normalized)


def load_chunk_records(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate JSONL chunks produced by Module 02."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Chunk file not found: {source}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} in {source}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object.")

            chunk_id = str(record.get("chunk_id", "")).strip()
            text = record.get("text")
            metadata = record.get("metadata")

            if not chunk_id:
                raise ValueError(f"Line {line_number} has no chunk_id.")
            if chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id on line {line_number}: {chunk_id}")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Line {line_number} has empty or invalid text.")
            if not isinstance(metadata, dict):
                raise ValueError(f"Line {line_number} has invalid metadata.")

            seen_ids.add(chunk_id)
            records.append(record)

    if not records:
        raise ValueError(f"No valid chunk records were found in {source}.")
    return records


def _record_search_text(record: dict[str, Any]) -> str:
    """Add selected metadata fields to the searchable passage text."""
    metadata = record.get("metadata", {})
    fields: list[str] = [record.get("text", "")]
    for key in ("title", "product", "doc_type", "doc_id", "section_title", "section_path_text"):
        value = metadata.get(key)
        if isinstance(value, (str, int, float)):
            fields.append(str(value))
    return " ".join(fields)


def is_customer_visible(metadata: dict[str, Any]) -> bool:
    """Fail closed: customer retrieval only allows active public documents."""
    return (
        metadata.get("status") == "active"
        and metadata.get("audience") == "public"
    )


class KeywordSearchIndex:
    """In-memory BM25 index over Module 02 chunks.

    Build one instance when the application starts and reuse it for incoming
    questions. For this 144-chunk course dataset, rebuilding per CLI process is
    acceptable; the production web application should keep it in memory.
    """

    def __init__(self, records: Iterable[dict[str, Any]]) -> None:
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "rank-bm25 is not installed. Run: uv add rank-bm25"
            ) from exc

        self.records = list(records)
        if not self.records:
            raise ValueError("Cannot build a BM25 index from an empty record set.")

        self._record_by_id: dict[str, dict[str, Any]] = {}
        tokenized_corpus: list[list[str]] = []
        self._token_sets: list[set[str]] = []
        for position, record in enumerate(self.records):
            chunk_id = str(record.get("chunk_id", "")).strip()
            text = record.get("text")
            metadata = record.get("metadata")
            if not chunk_id or not isinstance(text, str) or not isinstance(metadata, dict):
                raise ValueError(f"Invalid chunk record at position {position}.")
            if chunk_id in self._record_by_id:
                raise ValueError(f"Duplicate chunk_id: {chunk_id}")

            tokens = tokenize(_record_search_text(record))
            if not tokens:
                raise ValueError(f"Chunk {chunk_id} contains no searchable tokens.")
            self._record_by_id[chunk_id] = record
            tokenized_corpus.append(tokens)
            self._token_sets.append(set(tokens))

        self._bm25 = BM25Okapi(tokenized_corpus)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "KeywordSearchIndex":
        return cls(load_chunk_records(path))

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        customer_only: bool = True,
    ) -> list[dict[str, Any]]:
        """Return BM25-ranked records, with customer filtering enabled by default.

        Filtering is applied before truncating the ranking. This prevents
        internal/superseded records from consuming the customer result slots.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        # BM25Okapi can assign negative IDF values to very common terms in
        # small corpora. Do not interpret score <= 0 as "no lexical match".
        # Instead, use token overlap to identify genuine candidates, then rank
        # those candidates by the BM25 score (which may be negative).
        matched_positions = [
            index
            for index, token_set in enumerate(self._token_sets)
            if token_set.intersection(query_tokens)
        ]
        ranked_positions = sorted(
            matched_positions,
            key=lambda index: float(scores[index]),
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        for position in ranked_positions:
            score = float(scores[position])
            record = self.records[position]
            metadata = record["metadata"]
            if customer_only and not is_customer_visible(metadata):
                continue

            results.append(
                {
                    "chunk_id": record["chunk_id"],
                    "text": record["text"],
                    "metadata": metadata,
                    "bm25_score": score,
                }
            )
            if len(results) >= top_k:
                break

        return results
