"""Locate and load Markdown files from the ShieldBot knowledge base."""

from __future__ import annotations

from pathlib import Path

from .models import RawDocument


README_NAMES = {"readme.md"}


def resolve_knowledge_base_root(input_path: str | Path) -> Path:
    """Resolve either the extracted folder or its parent folder.

    The supplied ZIP extracts to a folder named ``ceylon_shield_knowledge_base``.
    This function accepts either that folder directly or its parent.
    """
    root = Path(input_path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Knowledge-base path does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Knowledge-base path is not a directory: {root}")

    nested_root = root / "ceylon_shield_knowledge_base"
    if nested_root.is_dir():
        root = nested_root

    return root


def discover_markdown_files(root: str | Path) -> list[Path]:
    """Return Markdown knowledge documents in a stable order.

    README.md is excluded because it describes the dataset rather than serving
    as a policy/operational knowledge document.
    """
    base = Path(root).resolve()
    return sorted(
        (
            path
            for path in base.rglob("*.md")
            if path.is_file() and path.name.casefold() not in README_NAMES
        ),
        key=lambda path: path.as_posix().casefold(),
    )


def load_markdown_file(path: Path, root: Path) -> RawDocument:
    """Read one Markdown file as UTF-8 and return its project-relative path."""
    raw_text = path.read_text(encoding="utf-8-sig")
    relative_path = path.resolve().relative_to(root.resolve()).as_posix()
    return RawDocument(
        path=str(path.resolve()),
        relative_path=relative_path,
        raw_text=raw_text,
    )
