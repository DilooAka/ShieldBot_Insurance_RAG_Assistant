"""Profile the ShieldBot Markdown knowledge base before building the RAG index.

Usage (from the ShieldBot project root):
    python scripts/audit_knowledge_base.py

You can override the input and output folders:
    python scripts/audit_knowledge_base.py \
        --knowledge-base data/knowledge_base \
        --output-dir reports

The script reads the local knowledge base and writes only an inventory CSV and
summary JSON. It does not create embeddings or modify source documents.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

REQUIRED_METADATA_FIELDS = (
    "doc_id",
    "title",
    "product",
    "doc_type",
    "version",
    "effective_date",
    "status",
    "audience",
)

VALID_STATUSES = {"active", "superseded"}
VALID_AUDIENCES = {"public", "internal"}

FRONT_MATTER_PATTERN = re.compile(
    r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|$)",
    flags=re.DOTALL,
)
HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", flags=re.MULTILINE)
BACKTICK_REFERENCE_PATTERN = re.compile(r"`([^`\r\n]+\.md)`", flags=re.IGNORECASE)
MARKDOWN_LINK_PATTERN = re.compile(
    r"\]\(([^)]+\.md)(?:#[^)]*)?\)", flags=re.IGNORECASE
)
TABLE_SEPARATOR_PATTERN = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$"
)


def locate_knowledge_base_root(input_path: Path) -> Path:
    """Accept either the extracted folder or its parent directory."""
    if not input_path.exists():
        raise FileNotFoundError(f"Knowledge-base folder does not exist: {input_path}")
    if not input_path.is_dir():
        raise NotADirectoryError(f"Expected a folder, received: {input_path}")

    nested = input_path / "ceylon_shield_knowledge_base"
    if nested.is_dir():
        return nested
    return input_path


def parse_front_matter(text: str) -> tuple[dict[str, Any], str, str | None]:
    """Return (metadata, Markdown body, parsing error)."""
    match = FRONT_MATTER_PATTERN.match(text)
    if not match:
        return {}, text, "YAML front matter was not found at the start of the file."

    try:
        metadata = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        return {}, text[match.end() :], f"Invalid YAML front matter: {exc}"

    if not isinstance(metadata, dict):
        return {}, text[match.end() :], "YAML front matter must be a mapping of fields."

    return metadata, text[match.end() :], None


def count_markdown_tables(markdown_body: str) -> tuple[int, int]:
    """Count Markdown table blocks and their data rows.

    A table is recognized when a pipe-containing header line is followed by a
    Markdown separator row. This is suitable for the supplied knowledge base.
    """
    lines = markdown_body.splitlines()
    table_count = 0
    data_row_count = 0
    index = 0

    while index < len(lines) - 1:
        header_line = lines[index]
        separator_line = lines[index + 1]
        is_header = "|" in header_line and header_line.strip().startswith("|")

        if is_header and TABLE_SEPARATOR_PATTERN.match(separator_line):
            table_count += 1
            index += 2

            while index < len(lines) and lines[index].strip().startswith("|"):
                data_row_count += 1
                index += 1
        else:
            index += 1

    return table_count, data_row_count


def find_document_references(markdown_body: str) -> list[str]:
    """Find Markdown filename references, removing duplicate mentions."""
    refs = set(BACKTICK_REFERENCE_PATTERN.findall(markdown_body))
    refs.update(MARKDOWN_LINK_PATTERN.findall(markdown_body))
    return sorted(refs, key=str.casefold)


def stringify_metadata_value(value: Any) -> str:
    """Convert YAML values (including dates) into stable CSV-friendly text."""
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def audit_knowledge_base(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    document_paths = sorted(
        path
        for path in root.rglob("*.md")
        if path.is_file() and path.name.casefold() != "readme.md"
    )
    all_markdown_paths = [path for path in root.rglob("*.md") if path.is_file()]
    known_filenames = {path.name.casefold() for path in document_paths}

    inventory: list[dict[str, Any]] = []
    warnings: list[str] = []
    doc_id_to_paths: dict[str, list[str]] = defaultdict(list)
    metadata_counts: dict[str, Counter[str]] = {
        field: Counter() for field in ("status", "audience", "product", "doc_type")
    }
    total_tables = 0
    total_table_rows = 0
    total_headings = 0
    documents_with_tables = 0
    broken_references: list[dict[str, str]] = []

    for path in document_paths:
        try:
            raw_text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            warnings.append(f"Could not decode {path.relative_to(root)} as UTF-8: {exc}")
            continue

        metadata, body, yaml_error = parse_front_matter(raw_text)
        relative_path = path.relative_to(root).as_posix()
        missing_fields = [
            field
            for field in REQUIRED_METADATA_FIELDS
            if metadata.get(field) is None or str(metadata.get(field)).strip() == ""
        ]
        headings = [match.group(2).strip() for match in HEADING_PATTERN.finditer(body)]
        table_count, table_row_count = count_markdown_tables(body)
        references = find_document_references(body)

        total_tables += table_count
        total_table_rows += table_row_count
        total_headings += len(headings)
        documents_with_tables += int(table_count > 0)

        doc_id = stringify_metadata_value(metadata.get("doc_id"))
        if doc_id:
            doc_id_to_paths[doc_id].append(relative_path)

        for field in metadata_counts:
            value = metadata.get(field)
            if value is not None:
                metadata_counts[field][str(value)] += 1

        for reference in references:
            referenced_filename = PurePosixPath(reference.replace("\\", "/")).name
            if referenced_filename.casefold() not in known_filenames:
                broken_references.append(
                    {"source_document": relative_path, "missing_reference": reference}
                )

        row = {
            "path": relative_path,
            "doc_id": doc_id,
            "title": stringify_metadata_value(metadata.get("title")),
            "product": stringify_metadata_value(metadata.get("product")),
            "doc_type": stringify_metadata_value(metadata.get("doc_type")),
            "version": stringify_metadata_value(metadata.get("version")),
            "effective_date": stringify_metadata_value(metadata.get("effective_date")),
            "expiry_date": stringify_metadata_value(metadata.get("expiry_date")),
            "status": stringify_metadata_value(metadata.get("status")),
            "audience": stringify_metadata_value(metadata.get("audience")),
            "supersedes": stringify_metadata_value(metadata.get("supersedes")),
            "superseded_by": stringify_metadata_value(metadata.get("superseded_by")),
            "confidentiality": stringify_metadata_value(metadata.get("confidentiality")),
            "heading_count": len(headings),
            "headings": json.dumps(headings, ensure_ascii=False),
            "table_count": table_count,
            "table_data_rows": table_row_count,
            "references": json.dumps(references, ensure_ascii=False),
            "missing_required_fields": "; ".join(missing_fields),
            "yaml_error": yaml_error or "",
        }
        inventory.append(row)

        if yaml_error:
            warnings.append(f"{relative_path}: {yaml_error}")
        if missing_fields:
            warnings.append(
                f"{relative_path}: missing required metadata: {', '.join(missing_fields)}"
            )
        if metadata.get("status") not in VALID_STATUSES:
            warnings.append(
                f"{relative_path}: unexpected status value {metadata.get('status')!r}"
            )
        if metadata.get("audience") not in VALID_AUDIENCES:
            warnings.append(
                f"{relative_path}: unexpected audience value {metadata.get('audience')!r}"
            )

    duplicate_doc_ids = {
        doc_id: paths for doc_id, paths in doc_id_to_paths.items() if len(paths) > 1
    }
    for doc_id, paths in duplicate_doc_ids.items():
        warnings.append(f"Duplicate doc_id {doc_id!r}: {', '.join(paths)}")

    known_doc_ids = set(doc_id_to_paths)
    for row in inventory:
        for relation in ("supersedes", "superseded_by"):
            related_id = row[relation]
            if related_id and related_id not in known_doc_ids:
                warnings.append(
                    f"{row['path']}: {relation} points to unknown doc_id {related_id!r}"
                )

    summary = {
        "knowledge_base_root": str(root),
        "markdown_files_including_readme": len(all_markdown_paths),
        "documents_excluding_readme": len(inventory),
        "top_level_document_folders": sorted(
            {
                path.relative_to(root).parts[0]
                for path in document_paths
                if len(path.relative_to(root).parts) > 1
            }
        ),
        "folder_count": len(
            {
                path.relative_to(root).parts[0]
                for path in document_paths
                if len(path.relative_to(root).parts) > 1
            }
        ),
        "status_counts": dict(metadata_counts["status"]),
        "audience_counts": dict(metadata_counts["audience"]),
        "product_counts": dict(metadata_counts["product"]),
        "document_type_counts": dict(metadata_counts["doc_type"]),
        "documents_with_tables": documents_with_tables,
        "markdown_table_blocks": total_tables,
        "table_data_rows": total_table_rows,
        "heading_count": total_headings,
        "unique_doc_ids": len(doc_id_to_paths),
        "duplicate_doc_ids": duplicate_doc_ids,
        "broken_document_references": broken_references,
        "warning_count": len(warnings),
        "warnings": warnings,
    }

    return inventory, summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a document inventory and data-quality report for ShieldBot."
    )
    parser.add_argument(
        "--knowledge-base",
        type=Path,
        default=Path("data/knowledge_base"),
        help="Extracted knowledge-base folder (default: data/knowledge_base).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help="Folder for the CSV and JSON reports (default: reports).",
    )
    args = parser.parse_args()

    try:
        root = locate_knowledge_base_root(args.knowledge_base)
        inventory, summary = audit_knowledge_base(root)
    except (FileNotFoundError, NotADirectoryError, PermissionError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    inventory_path = args.output_dir / "document_inventory.csv"
    summary_path = args.output_dir / "audit_summary.json"

    if inventory:
        with inventory_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(inventory[0].keys()))
            writer.writeheader()
            writer.writerows(inventory)
    else:
        print("WARNING: No Markdown documents were found.", file=sys.stderr)

    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nShieldBot Knowledge Base Audit")
    print("-" * 34)
    print(f"Knowledge base:          {root}")
    print(f"Documents inspected:    {summary['documents_excluding_readme']}")
    print(f"Folders containing docs:{summary['folder_count']:>5}")
    print(f"Documents with tables:  {summary['documents_with_tables']}")
    print(f"Markdown table blocks:  {summary['markdown_table_blocks']}")
    print(f"Headings found:         {summary['heading_count']}")
    print(f"Duplicate doc IDs:      {len(summary['duplicate_doc_ids'])}")
    print(f"Broken references:      {len(summary['broken_document_references'])}")
    print(f"Warnings:               {summary['warning_count']}")
    print(f"\nCSV inventory: {inventory_path.resolve()}")
    print(f"JSON summary:  {summary_path.resolve()}")

    if summary["warnings"]:
        print("\nWarnings:")
        for warning in summary["warnings"]:
            print(f"- {warning}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
