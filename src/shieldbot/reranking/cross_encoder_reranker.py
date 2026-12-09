"""Cross-encoder reranking for ShieldBot hybrid retrieval candidates."""

from __future__ import annotations

import math
from typing import Any, Protocol, Sequence


DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEFAULT_MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 16


class _PredictModel(Protocol):
    def predict(
        self,
        sentences: Sequence[tuple[str, str]],
        *,
        batch_size: int = 32,
        show_progress_bar: bool | None = None,
    ) -> Any: ...


class CrossEncoderReranker:
    """Score query/passage pairs and reorder an already-retrieved candidate set.

    The model is loaded locally through Sentence Transformers. It does not call
    an LLM API and it does not create embeddings. A CrossEncoder jointly
    processes each (query, passage) pair and returns a relevance-ranking score.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        device: str = "cpu",
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
        model: _PredictModel | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name cannot be empty.")
        if max_length <= 0:
            raise ValueError("max_length must be greater than zero.")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        self.model_name = model_name.strip()
        self.device = device
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)

        if model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise RuntimeError(
                    "Sentence Transformers is required for reranking. "
                    "Install it with: uv add sentence-transformers"
                ) from exc

            # The first run downloads model files from Hugging Face if they are
            # not already cached. Inference then runs on the selected device.
            self.model = CrossEncoder(
                self.model_name,
                device=device,
                max_length=max_length,
            )
        else:
            # Injection keeps unit tests independent from network/model downloads.
            self.model = model

    @staticmethod
    def _as_score_list(raw_scores: Any) -> list[float]:
        """Convert common NumPy/list score outputs to a flat Python list."""
        if hasattr(raw_scores, "tolist"):
            raw_scores = raw_scores.tolist()
        if isinstance(raw_scores, (int, float)):
            values = [raw_scores]
        elif isinstance(raw_scores, (list, tuple)):
            values = list(raw_scores)
        else:
            raise TypeError("The reranker returned an unsupported score format.")

        flattened: list[float] = []
        for value in values:
            if isinstance(value, (list, tuple)):
                if len(value) != 1:
                    raise ValueError("Expected one relevance score per candidate.")
                value = value[0]
            try:
                score = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("The reranker returned a non-numeric score.") from exc
            if not math.isfinite(score):
                raise ValueError("The reranker returned a non-finite score.")
            flattened.append(score)
        return flattened

    def rerank(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        *,
        top_k: int | None = None,
        batch_size: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return candidates sorted by CrossEncoder score (highest first).

        Existing fields such as chunk_id, text, metadata and rrf_score are
        preserved. Two fields are added: rerank_score and rerank_rank.
        Scores from the default MS MARCO model are raw ranking logits; they are
        not probabilities and must not be presented as answer confidence.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query cannot be empty.")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be greater than zero when supplied.")
        effective_batch_size = self.batch_size if batch_size is None else batch_size
        if effective_batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")
        if not candidates:
            return []

        pairs: list[tuple[str, str]] = []
        for index, candidate in enumerate(candidates):
            if not isinstance(candidate, dict):
                raise ValueError(f"Candidate at position {index} must be a dictionary.")
            chunk_id = str(candidate.get("chunk_id", "")).strip()
            passage = candidate.get("text")
            if not chunk_id:
                raise ValueError(f"Candidate at position {index} has no chunk_id.")
            if not isinstance(passage, str) or not passage.strip():
                raise ValueError(f"Candidate {chunk_id} has empty or invalid text.")
            pairs.append((query.strip(), passage))

        raw_scores = self.model.predict(
            pairs,
            batch_size=effective_batch_size,
            show_progress_bar=False,
        )
        scores = self._as_score_list(raw_scores)
        if len(scores) != len(candidates):
            raise ValueError(
                "The reranker returned a different number of scores than candidates: "
                f"{len(scores)} scores for {len(candidates)} candidates."
            )

        # Include original position as a stable tie-breaker.
        scored = [
            (index, dict(candidate), scores[index])
            for index, candidate in enumerate(candidates)
        ]
        scored.sort(key=lambda item: (-item[2], item[0]))

        if top_k is not None:
            scored = scored[:top_k]

        results: list[dict[str, Any]] = []
        for rank, (_original_index, candidate, score) in enumerate(scored, start=1):
            candidate["rerank_score"] = score
            candidate["rerank_rank"] = rank
            candidate["reranker_model"] = self.model_name
            results.append(candidate)
        return results
