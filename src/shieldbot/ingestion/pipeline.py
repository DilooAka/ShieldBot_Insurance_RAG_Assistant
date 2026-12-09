"""Orchestrate document loading, validation, chunking and report writing."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .chunker import chunk_document
from .loader import discover_markdown_files, load_markdown_file, resolve_knowledge_base_root
from .metadata import MetadataError, parse_front_matter, validate_metadata


QUALITY_LOG_FIELDS = [
    "source_path",
    "doc_id",
    "title",
    "status",
    "audience",
    "document_hash",
    "chunk_count",
    "table_chunk_count",
    "oversized_chunk_count",
    "result",
    "issues",
]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _write_quality_log(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=QUALITY_LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def run_ingestion(
    *,
    knowledge_base_path: str | Path,
    output_dir: str | Path,
    max_chars: int = 1800,
) -> dict[str, Any]:
    """Run the full Module 02 ingestion pipeline and write its outputs.

    All valid documents are ingested, including superseded and internal
    documents. Their metadata is preserved so that later retrieval and access
    control can apply the correct filters. This module does not make documents
    customer-visible and does not build embeddings.
    """
    root = resolve_knowledge_base_root(knowledge_base_path)
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    document_paths = discover_markdown_files(root)
    if not document_paths:
        raise RuntimeError(f"No Markdown knowledge documents found under: {root}")

    all_chunks: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    seen_doc_ids: dict[str, str] = {}
    status_counts: Counter[str] = Counter()
    audience_counts: Counter[str] = Counter()
    skipped_documents = 0
    total_table_chunks = 0
    total_oversized_chunks = 0

    for path in document_paths:
        relative_path = path.relative_to(root).as_posix()
        quality: dict[str, Any] = {
            "source_path": relative_path,
            "doc_id": "",
            "title": "",
            "status": "",
            "audience": "",
            "document_hash": "",
            "chunk_count": 0,
            "table_chunk_count": 0,
            "oversized_chunk_count": 0,
            "result": "skipped",
            "issues": "",
        }
        issues: list[str] = []

        try:
            raw_document = load_markdown_file(path, root)
            document_hash = _sha256_text(raw_document.raw_text)
            metadata, body = parse_front_matter(raw_document.raw_text)
            issues.extend(validate_metadata(metadata))

            doc_id = str(metadata.get("doc_id", "")).strip()
            quality.update(
                {
                    "doc_id": doc_id,
                    "title": str(metadata.get("title", "")),
                    "status": str(metadata.get("status", "")),
                    "audience": str(metadata.get("audience", "")),
                    "document_hash": document_hash,
                }
            )

            if doc_id and doc_id in seen_doc_ids:
                issues.append(
                    f"Duplicate doc_id '{doc_id}' also appears in {seen_doc_ids[doc_id]}."
                )
            elif doc_id:
                seen_doc_ids[doc_id] = relative_path

            if not body.strip():
                issues.append("Document body is empty after YAML front matter.")

            if issues:
                skipped_documents += 1
                quality["issues"] = " | ".join(issues)
                quality_rows.append(quality)
                continue

            chunks = chunk_document(
                markdown=body,
                document_metadata=metadata,
                source_path=relative_path,
                document_hash=document_hash,
                max_chars=max_chars,
            )

            if not chunks:
                skipped_documents += 1
                quality["issues"] = "No content chunks were generated from this document."
                quality_rows.append(quality)
                continue

            for chunk in chunks:
                all_chunks.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "text": chunk.text,
                        "metadata": chunk.metadata,
                    }
                )

            table_count = sum(1 for chunk in chunks if chunk.metadata["contains_table"])
            oversized_count = sum(1 for chunk in chunks if chunk.metadata["is_oversized"])
            total_table_chunks += table_count
            total_oversized_chunks += oversized_count
            status_counts[str(metadata["status"])] += 1
            audience_counts[str(metadata["audience"])] += 1

            quality.update(
                {
                    "chunk_count": len(chunks),
                    "table_chunk_count": table_count,
                    "oversized_chunk_count": oversized_count,
                    "result": "success",
                    "issues": "",
                }
            )
            quality_rows.append(quality)

        except (OSError, UnicodeError, MetadataError, ValueError) as exc:
            skipped_documents += 1
            quality["issues"] = str(exc)
            quality_rows.append(quality)

    chunks_path = destination / "document_chunks.jsonl"
    quality_path = destination / "ingestion_quality_log.csv"
    summary_path = destination / "ingestion_summary.json"

    _write_jsonl(chunks_path, all_chunks)
    _write_quality_log(quality_path, quality_rows)

    summary = {
        "knowledge_base_root": str(root),
        "output_directory": str(destination),
        "documents_discovered": len(document_paths),
        "documents_ingested": len(document_paths) - skipped_documents,
        "documents_skipped": skipped_documents,
        "chunks_created": len(all_chunks),
        "table_chunks_created": total_table_chunks,
        "oversized_chunks": total_oversized_chunks,
        "status_counts": dict(sorted(status_counts.items())),
        "audience_counts": dict(sorted(audience_counts.items())),
        "max_chars_target": max_chars,
        "chunking_rule": "Markdown heading sections; tables preserved as whole blocks with repeated section context.",
        "note": (
            "Superseded and internal documents are intentionally included with metadata. "
            "Customer access filtering is implemented in the retrieval/security layer, not ingestion."
        ),
        "outputs": {
            "chunks": str(chunks_path),
            "quality_log": str(quality_path),
            "summary": str(summary_path),
        },
    }

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    return summary
