"""Defence-in-depth filtering and citation-ready evidence preparation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .models import EvidenceChunk, SourceCitation


@dataclass(frozen=True)
class EvidenceBuildResult:
    evidence: tuple[EvidenceChunk, ...]
    rejected_count: int
    omitted_count: int
    total_characters: int


class EvidenceBuilder:
    """Build a bounded, provenance-preserving customer evidence bundle.

    Customer mode fails closed: a chunk is usable only when its metadata
    explicitly says status=active and audience=public. Missing provenance is
    rejected rather than guessed. This is a second barrier after Module 04.
    """

    REQUIRED_FIELDS = ("doc_id", "title", "version", "effective_date")

    def __init__(
        self,
        *,
        max_chunks: int = 5,
        max_total_chars: int = 12_000,
        max_chunk_chars: int = 4_500,
    ) -> None:
        if max_chunks <= 0 or max_total_chars <= 0 or max_chunk_chars <= 0:
            raise ValueError("Evidence limits must be positive.")
        self.max_chunks = int(max_chunks)
        self.max_total_chars = int(max_total_chars)
        self.max_chunk_chars = int(max_chunk_chars)

    def build(self, results: Iterable[dict[str, Any]]) -> EvidenceBuildResult:
        evidence: list[EvidenceChunk] = []
        seen: set[str] = set()
        rejected = 0
        omitted = 0
        used_chars = 0

        for result in results:
            if not isinstance(result, dict):
                rejected += 1
                continue

            chunk_id = result.get("chunk_id")
            text = result.get("text")
            metadata = result.get("metadata")
            if (
                not isinstance(chunk_id, str)
                or not chunk_id.strip()
                or chunk_id in seen
                or not isinstance(text, str)
                or not text.strip()
                or not isinstance(metadata, dict)
            ):
                rejected += 1
                continue

            # Mandatory customer visibility filter. Do not infer missing values.
            if metadata.get("status") != "active" or metadata.get("audience") != "public":
                rejected += 1
                continue

            if any(
                not isinstance(metadata.get(field), str)
                or not str(metadata.get(field)).strip()
                for field in self.REQUIRED_FIELDS
            ):
                rejected += 1
                continue

            section = metadata.get("section_path_text") or metadata.get("section_title")
            if not isinstance(section, str) or not section.strip():
                rejected += 1
                continue

            clean_text = text.strip()
            if len(clean_text) > self.max_chunk_chars:
                # Do not silently truncate evidence; truncated clauses/tables can
                # change policy meaning. Omit the oversized chunk instead.
                omitted += 1
                continue
            if len(evidence) >= self.max_chunks or used_chars + len(clean_text) > self.max_total_chars:
                omitted += 1
                continue

            source = SourceCitation(
                chunk_id=chunk_id.strip(),
                doc_id=metadata["doc_id"].strip(),
                title=metadata["title"].strip(),
                section=section.strip(),
                version=metadata["version"].strip(),
                effective_date=metadata["effective_date"].strip(),
                source_file=str(metadata.get("source_file") or metadata.get("source_path") or ""),
            )
            evidence.append(
                EvidenceChunk(chunk_id=chunk_id.strip(), text=clean_text, source=source)
            )
            seen.add(chunk_id)
            used_chars += len(clean_text)

        return EvidenceBuildResult(
            evidence=tuple(evidence),
            rejected_count=rejected,
            omitted_count=omitted,
            total_characters=used_chars,
        )


def evidence_to_payload(evidence: Iterable[EvidenceChunk]) -> list[dict[str, Any]]:
    """Serialize only explicitly allow-listed provenance and evidence fields."""
    payload: list[dict[str, Any]] = []
    for item in evidence:
        payload.append(
            {
                "chunk_id": item.chunk_id,
                "source": {
                    "doc_id": item.source.doc_id,
                    "title": item.source.title,
                    "section": item.source.section,
                    "version": item.source.version,
                    "effective_date": item.source.effective_date,
                    "source_file": item.source.source_file,
                },
                "evidence_text": item.text,
            }
        )
    return payload
