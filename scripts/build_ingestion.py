"""Command-line entry point for ShieldBot Module 02 ingestion."""

from __future__ import annotations

import argparse
import json

from shieldbot.ingestion.pipeline import run_ingestion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load ShieldBot Markdown documents, validate metadata and create structured chunks."
    )
    parser.add_argument(
        "--knowledge-base",
        default="data/knowledge_base",
        help="Extracted knowledge-base folder or its parent (default: data/knowledge_base).",
    )
    parser.add_argument(
        "--output-dir",
        default="storage/ingestion",
        help="Directory for JSONL chunks and ingestion reports (default: storage/ingestion).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=1800,
        help="Target maximum characters when grouping non-table blocks (default: 1800).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_ingestion(
        knowledge_base_path=args.knowledge_base,
        output_dir=args.output_dir,
        max_chars=args.max_chars,
    )
    print("\nShieldBot — Module 02: Document Ingestion")
    print("=" * 48)
    print(f"Documents discovered : {summary['documents_discovered']}")
    print(f"Documents ingested   : {summary['documents_ingested']}")
    print(f"Documents skipped    : {summary['documents_skipped']}")
    print(f"Chunks created       : {summary['chunks_created']}")
    print(f"Table chunks         : {summary['table_chunks_created']}")
    print(f"Oversized chunks     : {summary['oversized_chunks']}")
    print(f"Status counts        : {json.dumps(summary['status_counts'])}")
    print(f"Audience counts      : {json.dumps(summary['audience_counts'])}")
    print("\nOutputs:")
    for name, path in summary["outputs"].items():
        print(f"  {name:12} {path}")

    if summary["documents_skipped"]:
        print("\nWARNING: Some documents were skipped. Review ingestion_quality_log.csv.")
    else:
        print("\nSUCCESS: All discovered knowledge documents were ingested.")


if __name__ == "__main__":
    main()
