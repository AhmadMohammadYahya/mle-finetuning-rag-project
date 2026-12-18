"""Cross-encoder reranker: scores (query, passage) pairs jointly for sharper relevance."""

from collections.abc import Sequence
from typing import Protocol

from src.config import DEFAULT_RERANKER_MODEL, DEFAULT_RERANKER_REVISION


class Reranker(Protocol):
    """Scores candidate passages against a query; higher is more relevant."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Lazy-loaded sentence-transformers CrossEncoder pinned to a Hugging Face commit."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        revision: str | None = DEFAULT_RERANKER_REVISION,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self._model = None

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name, revision=self.revision or None, device="cpu"
            )
        scores = self._model.predict(
            [(query, passage) for passage in passages], show_progress_bar=False
        )
        return [float(s) for s in scores]
