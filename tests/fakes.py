"""Deterministic offline test fakes for embedders and rerankers."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from src.data_audit import normalize_question


class HashEmbedder:
    """Stateless L2-normalized hashed bag-of-words embedder for fast offline unit tests."""

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim
        self.model_name = "fake/hash-embedder"
        self.revision = "test"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in normalize_question(text).split():
                bucket = sum(ord(ch) * (idx + 1) for idx, ch in enumerate(tok)) % self._dim
                mat[i, bucket] += 1.0
            norm = float(np.linalg.norm(mat[i]))
            if norm > 0:
                mat[i] /= norm
        return mat
