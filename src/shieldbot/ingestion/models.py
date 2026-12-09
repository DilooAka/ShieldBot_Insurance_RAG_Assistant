"""Small data models used by the ingestion pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RawDocument:
    """A Markdown file discovered in the knowledge base."""

    path: str
    relative_path: str
    raw_text: str


@dataclass(frozen=True)
class ContentBlock:
    """An indivisible Markdown content block (paragraph, table, list, code)."""

    block_type: str
    text: str


@dataclass(frozen=True)
class MarkdownSection:
    """Content belonging to one Markdown heading and its heading ancestry."""

    heading_path: tuple[str, ...]
    heading_level: int | None
    blocks: tuple[ContentBlock, ...]


@dataclass(frozen=True)
class DocumentChunk:
    """A searchable text chunk and its source metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
