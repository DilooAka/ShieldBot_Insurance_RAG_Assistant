"""Convert ingestion metadata to Chroma-compatible metadata values."""

from __future__ import annotations

import json
import math
from typing import Any


_ALLOWED_SCALAR_TYPES = (str, int, float, bool)


def to_chroma_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Return metadata using Chroma-supported scalar or homogeneous arrays.

    Module 02 emits a `section_path` list of strings. Chroma supports arrays in
    metadata when every element has the same primitive type, so this is kept as
    a string array. Nested objects are serialized to JSON strings defensively.
    None values are omitted because they are not useful for filtering.
    """
    if not isinstance(metadata, dict):
        raise TypeError("Chunk metadata must be a dictionary.")

    clean: dict[str, Any] = {}
    for raw_key, value in metadata.items():
        key = str(raw_key).strip()
        if not key or value is None:
            continue

        if type(value) in _ALLOWED_SCALAR_TYPES:
            if isinstance(value, float) and not math.isfinite(value):
                continue
            clean[key] = value
            continue

        if isinstance(value, list):
            if not value:
                continue
            element_types = {type(item) for item in value}
            if len(element_types) == 1 and next(iter(element_types)) in _ALLOWED_SCALAR_TYPES:
                if all(not isinstance(item, float) or math.isfinite(item) for item in value):
                    clean[key] = value
                    continue
            clean[key] = json.dumps(value, ensure_ascii=False, default=str)
            continue

        if isinstance(value, dict):
            clean[key] = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
            continue

        clean[key] = str(value)

    return clean
