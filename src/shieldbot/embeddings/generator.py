"""Generate document and query embeddings with Sentence Transformers.

The default model is BAAI/bge-small-en-v1.5. It produces 384-dimensional
embeddings. BGE v1.5 recommends adding a short instruction to search queries,
while leaving document passages unmodified.
"""

from __future__ import annotations

from typing import Sequence

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class EmbeddingGenerator:
    """Thin wrapper around SentenceTransformer with consistent settings."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "cpu",
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name cannot be empty.")
        if not device.strip():
            raise ValueError("device cannot be empty.")

        # Lazy import keeps non-embedding modules lightweight and gives a clear
        # error if the optional project dependency has not yet been installed.
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "Sentence Transformers is not installed. Run: "
                "uv add sentence-transformers"
            ) from exc

        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        self.dimension = int(self.model.get_sentence_embedding_dimension())
        self.max_seq_length = int(self.model.max_seq_length)

        if self.dimension <= 0:
            raise RuntimeError("The embedding model returned an invalid dimension.")

    def token_lengths(self, texts: Sequence[str]) -> list[int]:
        """Return tokenizer lengths without truncating the input texts."""
        if not texts:
            return []

        tokenized = self.model.tokenizer(
            list(texts),
            add_special_tokens=True,
            padding=False,
            truncation=False,
        )
        return [len(token_ids) for token_ids in tokenized["input_ids"]]

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 16,
        show_progress_bar: bool = True,
    ) -> list[list[float]]:
        """Encode document chunks; do not add the query instruction to passages."""
        clean_texts = self._validate_texts(texts)
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        vectors = self.model.encode(
            clean_texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        if len(vectors) != len(clean_texts):
            raise RuntimeError(
                "The embedding model returned a different number of vectors "
                "than the number of input documents."
            )

        return vectors.astype("float32").tolist()

    def embed_query(self, query: str) -> list[float]:
        """Encode one search query using the BGE retrieval instruction."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("query cannot be empty.")

        vector = self.model.encode(
            [f"{QUERY_INSTRUCTION}{clean_query}"],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        result = vector.astype("float32").tolist()

        if len(result) != self.dimension:
            raise RuntimeError(
                f"Expected {self.dimension} dimensions, received {len(result)}."
            )
        return result

    @staticmethod
    def _validate_texts(texts: Sequence[str]) -> list[str]:
        if not texts:
            raise ValueError("At least one text is required for embedding.")

        clean_texts: list[str] = []
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Text at position {index} is empty or invalid.")
            clean_texts.append(text)
        return clean_texts
