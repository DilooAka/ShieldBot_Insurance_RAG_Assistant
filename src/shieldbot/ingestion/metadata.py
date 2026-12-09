"""YAML front-matter parsing and metadata validation."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

import yaml


FRONT_MATTER_PATTERN = re.compile(
    r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)",
    flags=re.DOTALL,
)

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


class MetadataError(ValueError):
    """Raised when a document's YAML front matter cannot be parsed."""


def normalize_yaml_value(value: Any) -> Any:
    """Convert YAML-native dates and nested values into JSON-safe values."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): normalize_yaml_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalize_yaml_value(item) for item in value]
    return value


def parse_front_matter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Return normalized metadata and the Markdown body after front matter."""
    text = raw_text.lstrip("\ufeff")
    match = FRONT_MATTER_PATTERN.match(text)
    if not match:
        raise MetadataError("YAML front matter was not found at the start of the file.")

    try:
        parsed = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        raise MetadataError(f"Invalid YAML front matter: {exc}") from exc

    if not isinstance(parsed, dict):
        raise MetadataError("YAML front matter must contain a mapping of key/value fields.")

    metadata = normalize_yaml_value(parsed)
    body = text[match.end() :].strip()
    return metadata, body


def validate_metadata(metadata: dict[str, Any]) -> list[str]:
    """Return validation errors; preserve additional metadata fields."""
    errors: list[str] = []

    for field in REQUIRED_METADATA_FIELDS:
        value = metadata.get(field)
        if value is None or str(value).strip() == "":
            errors.append(f"Missing required metadata field: {field}")

    for field in ("doc_id", "title", "product", "doc_type", "version", "status", "audience"):
        value = metadata.get(field)
        if value is not None and not isinstance(value, str):
            errors.append(f"Metadata field '{field}' must be text, not {type(value).__name__}.")

    status = metadata.get("status")
    if isinstance(status, str) and status not in VALID_STATUSES:
        errors.append(
            f"Invalid status '{status}'. Expected one of: {', '.join(sorted(VALID_STATUSES))}."
        )

    audience = metadata.get("audience")
    if isinstance(audience, str) and audience not in VALID_AUDIENCES:
        errors.append(
            f"Invalid audience '{audience}'. Expected one of: {', '.join(sorted(VALID_AUDIENCES))}."
        )

    effective_date = metadata.get("effective_date")
    if effective_date:
        try:
            date.fromisoformat(str(effective_date))
        except ValueError:
            errors.append("Metadata field 'effective_date' must use YYYY-MM-DD format.")

    expiry_date = metadata.get("expiry_date")
    if expiry_date:
        try:
            date.fromisoformat(str(expiry_date))
        except ValueError:
            errors.append("Metadata field 'expiry_date' must use YYYY-MM-DD format when supplied.")

    return errors
