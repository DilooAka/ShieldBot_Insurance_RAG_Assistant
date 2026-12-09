
import json
from pathlib import Path


CHUNK_FILE = Path(
    "storage/ingestion/document_chunks.jsonl"
)


def load_chunks():
    if not CHUNK_FILE.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {CHUNK_FILE}"
        )

    chunks = []

    with CHUNK_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                chunks.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

    return chunks


def get_metadata(chunk):
    metadata = chunk.get("metadata", {})
    return metadata if isinstance(metadata, dict) else {}


def is_table_chunk(chunk):
    metadata = get_metadata(chunk)

    return (
        metadata.get("contains_table") is True
        or metadata.get("chunk_type") == "table"
    )


def display_chunk(chunk, label):
    metadata = get_metadata(chunk)

    print("\n" + "=" * 65)
    print(label)
    print("=" * 65)

    print("Chunk ID:", chunk.get("chunk_id"))
    print("Document ID:", metadata.get("doc_id"))
    print("Source:", metadata.get("source_path"))
    print("Section:", metadata.get("section_title"))
    print("Chunk type:", metadata.get("chunk_type"))
    print("Contains table:", metadata.get("contains_table"))

    print("\nCONTENT:\n")

    print(
        chunk.get("text", "")[:3000]
    )


def main():
    chunks = load_chunks()

    print("Total chunks:", len(chunks))

    normal_chunk = next(
        (c for c in chunks if not is_table_chunk(c)),
        None
    )

    table_chunk = next(
        (c for c in chunks if is_table_chunk(c)),
        None
    )

    if normal_chunk:
        display_chunk(normal_chunk, "NORMAL TEXT CHUNK")

    if table_chunk:
        display_chunk(table_chunk, "TABLE CHUNK")

    if not normal_chunk or not table_chunk:
        raise ValueError(
            "Could not locate both normal and table chunks."
        )


if __name__ == "__main__":
    main()
