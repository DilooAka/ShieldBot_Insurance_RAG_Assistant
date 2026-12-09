"""Markdown-aware section and chunk creation.

The chunker first recognizes headings and content blocks. It then packs whole
blocks into chunks. Markdown tables are atomic: their header, separator and
all rows are never split across chunks. Every chunk repeats the document title
and heading path so that a detached table still carries its section context.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any

from .models import ContentBlock, DocumentChunk, MarkdownSection


HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE_PATTERN = re.compile(r"^\s*(`{3,}|~{3,})")
TABLE_SEPARATOR_PATTERN = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$"
)


def _is_table_start(lines: list[str], index: int) -> bool:
    if index + 1 >= len(lines):
        return False
    header = lines[index].strip()
    separator = lines[index + 1].strip()
    return header.startswith("|") and "|" in header and bool(
        TABLE_SEPARATOR_PATTERN.match(separator)
    )


def split_markdown_into_sections(markdown: str) -> list[MarkdownSection]:
    """Split Markdown at headings while preserving the heading ancestry."""
    lines = markdown.splitlines()
    sections: list[MarkdownSection] = []
    heading_stack: list[tuple[int, str]] = []
    active_path: tuple[str, ...] = ()
    active_level: int | None = None
    section_lines: list[str] = []
    in_fence = False
    fence_marker: str | None = None

    def flush_section() -> None:
        nonlocal section_lines
        blocks = tuple(split_content_blocks("\n".join(section_lines)))
        if blocks:
            sections.append(
                MarkdownSection(
                    heading_path=active_path or ("Introduction",),
                    heading_level=active_level,
                    blocks=blocks,
                )
            )
        section_lines = []

    for line in lines:
        fence_match = FENCE_PATTERN.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker[0]
            elif fence_marker == marker[0]:
                in_fence = False
                fence_marker = None
            section_lines.append(line)
            continue

        heading_match = None if in_fence else HEADING_PATTERN.match(line)
        if heading_match:
            flush_section()
            level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()
            heading_stack = [item for item in heading_stack if item[0] < level]
            heading_stack.append((level, heading_text))
            active_path = tuple(item[1] for item in heading_stack)
            active_level = level
        else:
            section_lines.append(line)

    flush_section()
    return sections


def split_content_blocks(section_text: str) -> list[ContentBlock]:
    """Split section content into paragraph/list/code blocks and whole tables."""
    lines = section_text.splitlines()
    blocks: list[ContentBlock] = []
    index = 0

    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue

        fence_match = FENCE_PATTERN.match(lines[index])
        if fence_match:
            marker = fence_match.group(1)[0]
            collected = [lines[index]]
            index += 1
            while index < len(lines):
                collected.append(lines[index])
                closing = FENCE_PATTERN.match(lines[index])
                index += 1
                if closing and closing.group(1)[0] == marker:
                    break
            blocks.append(ContentBlock("code", "\n".join(collected).strip()))
            continue

        if _is_table_start(lines, index):
            collected = [lines[index], lines[index + 1]]
            index += 2
            while index < len(lines) and lines[index].strip().startswith("|"):
                collected.append(lines[index])
                index += 1
            blocks.append(ContentBlock("table", "\n".join(collected).strip()))
            continue

        collected = [lines[index]]
        index += 1
        while index < len(lines):
            if not lines[index].strip() or _is_table_start(lines, index):
                break
            if FENCE_PATTERN.match(lines[index]):
                break
            collected.append(lines[index])
            index += 1
        text = "\n".join(collected).strip()
        if text:
            blocks.append(ContentBlock("text", text))

    return blocks


def _render_chunk_text(document_title: str, heading_path: tuple[str, ...], body: str) -> str:
    section_label = " > ".join(heading_path)
    return f"Document: {document_title}\nSection: {section_label}\n\n{body}".strip()


def _safe_id_prefix(doc_id: str) -> str:
    normalized = unicodedata.normalize("NFKD", doc_id).encode("ascii", "ignore").decode()
    normalized = re.sub(r"[^A-Za-z0-9]+", "-", normalized).strip("-").lower()
    return normalized or "document"


def _make_chunk_id(doc_id: str, source_path: str, heading_path: tuple[str, ...], body: str) -> str:
    identity = "\n".join((doc_id, source_path, " > ".join(heading_path), body))
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return f"{_safe_id_prefix(doc_id)}-{digest}"


def chunk_document(
    *,
    markdown: str,
    document_metadata: dict[str, Any],
    source_path: str,
    document_hash: str,
    max_chars: int = 1800,
) -> list[DocumentChunk]:
    """Create heading-aware chunks while keeping each Markdown table intact.

    ``max_chars`` is a target for grouping ordinary blocks, not a hard limit.
    A single long paragraph, code block or table is not cut mid-block. Table
    chunks may exceed the target size so that their rows remain complete.
    """
    if max_chars < 300:
        raise ValueError("max_chars must be at least 300 to preserve useful context.")

    title = str(document_metadata.get("title", "Untitled document"))
    doc_id = str(document_metadata.get("doc_id", "document"))
    sections = split_markdown_into_sections(markdown)
    output: list[DocumentChunk] = []
    chunk_index = 0

    for section in sections:
        pending: list[ContentBlock] = []

        def emit(blocks: list[ContentBlock]) -> None:
            nonlocal chunk_index
            if not blocks:
                return
            body = "\n\n".join(block.text for block in blocks).strip()
            rendered = _render_chunk_text(title, section.heading_path, body)
            has_table = any(block.block_type == "table" for block in blocks)
            if has_table and len(blocks) == 1:
                chunk_type = "table"
            elif has_table:
                chunk_type = "mixed"
            else:
                chunk_type = "text"

            chunk_index += 1
            metadata = dict(document_metadata)
            metadata.update(
                {
                    "source_path": source_path,
                    "source_file": source_path.rsplit("/", 1)[-1],
                    "document_hash": document_hash,
                    "section_title": section.heading_path[-1],
                    "section_path": list(section.heading_path),
                    "section_path_text": " > ".join(section.heading_path),
                    "section_level": section.heading_level,
                    "chunk_index": chunk_index,
                    "chunk_type": chunk_type,
                    "contains_table": has_table,
                    "character_count": len(rendered),
                    "word_count": len(rendered.split()),
                    "is_oversized": len(rendered) > max_chars,
                }
            )
            output.append(
                DocumentChunk(
                    chunk_id=_make_chunk_id(doc_id, source_path, section.heading_path, body),
                    text=rendered,
                    metadata=metadata,
                )
            )

        for block in section.blocks:
            if block.block_type == "table":
                candidate = pending + [block]
                candidate_body = "\n\n".join(item.text for item in candidate)
                candidate_text = _render_chunk_text(title, section.heading_path, candidate_body)
                if pending and len(candidate_text) > max_chars:
                    emit(pending)
                    pending = []
                pending.append(block)
                emit(pending)
                pending = []
                continue

            candidate = pending + [block]
            candidate_body = "\n\n".join(item.text for item in candidate)
            candidate_text = _render_chunk_text(title, section.heading_path, candidate_body)
            if pending and len(candidate_text) > max_chars:
                emit(pending)
                pending = [block]
            else:
                pending.append(block)

            # A single oversized text/code/list block is retained whole and
            # explicitly marked is_oversized rather than cut arbitrarily.
            if len(pending) == 1:
                one_text = _render_chunk_text(title, section.heading_path, pending[0].text)
                if len(one_text) > max_chars:
                    emit(pending)
                    pending = []

        emit(pending)

    return output
