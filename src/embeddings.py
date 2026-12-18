"""Embedding abstraction and pinned SentenceTransformers implementation.

All vectors are L2-normalized so dot product equals cosine similarity in [-1, 1].
Injecting the `Embedder` protocol lets unit tests run offline with deterministic fakes.
"""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from src.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_REVISION


class Embedder(Protocol):
    """Minimal contract for dense text encoders."""

    @property
    def dimension(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Return an (N, D) float32 array of L2-normalized embeddings."""
        ...


class SentenceTransformerEmbedder:
    """Local CPU-friendly dense encoder pinned to a specific Hugging Face commit."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        revision: str | None = DEFAULT_EMBEDDING_REVISION,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.revision = revision
        self._model = SentenceTransformer(model_name, revision=revision or None, device="cpu")
        dim = (
            self._model.get_embedding_dimension()
            if hasattr(self._model, "get_embedding_dimension")
            else self._model.get_sentence_embedding_dimension()
        )
        if dim is None:
            raise RuntimeError(f"Could not determine embedding dimension for {model_name}")
        self._dimension = int(dim)

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)
