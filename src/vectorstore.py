"""Qdrant local-mode vector store retaining full chunk provenance."""

import uuid
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from src.embeddings import Embedder
from src.exceptions import RetrievalError
from src.models import Candidate, Chunk

COLLECTION = "northstar_hybrid_kb"
_ID_NAMESPACE = uuid.UUID("9e3d51a2-7b41-4e82-9a10-1b2c3d4e5f60")


def _point_id(chunk: Chunk) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, chunk.chunk_id))


class VectorStore:
    """One Qdrant collection holding L2-normalized chunk vectors and full Chunk payloads."""

    def __init__(
        self,
        client: QdrantClient,
        embedder: Embedder,
        collection: str = COLLECTION,
        *,
        include_title: bool = True,
    ) -> None:
        self._client = client
        self._embedder = embedder
        self._collection = collection
        self._include_title = include_title

    def rebuild(self, chunks: Sequence[Chunk]) -> int:
        """Replace the collection with fresh embeddings of `chunks`; returns chunk count."""
        if not chunks:
            raise RetrievalError("Cannot build a vector index from zero chunks")
        vectors = self._embedder.embed([c.index_text(self._include_title) for c in chunks])
        rows = vectors.tolist()

        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)

        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=qm.VectorParams(
                size=int(vectors.shape[1]), distance=qm.Distance.COSINE
            ),
        )
        self._client.upsert(
            collection_name=self._collection,
            points=[
                qm.PointStruct(
                    id=_point_id(chunk),
                    vector=row,
                    payload=chunk.model_dump(mode="json"),
                )
                for chunk, row in zip(chunks, rows, strict=True)
            ],
            wait=True,
        )
        return len(chunks)

    def search(self, query: str, top_k: int) -> list[Candidate]:
        """Return up to `top_k` closest chunks by cosine similarity."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not self._client.collection_exists(self._collection):
            raise RetrievalError(f"Collection '{self._collection}' has not been built yet")

        q_vec = self._embedder.embed([query])[0].tolist()
        response = self._client.query_points(
            collection_name=self._collection,
            query=q_vec,
            limit=top_k,
            with_payload=True,
        )
        candidates: list[Candidate] = []
        for point in response.points:
            try:
                chunk = Chunk.model_validate(point.payload or {})
            except ValidationError as exc:
                raise RetrievalError(f"Corrupt chunk payload for point {point.id}") from exc
            candidates.append(Candidate(chunk=chunk, score=float(point.score), stage="dense"))
        return candidates

    def close(self) -> None:
        self._client.close()


def open_vector_store(
    path: Path | None,
    embedder: Embedder,
    collection: str = COLLECTION,
    *,
    include_title: bool = True,
) -> VectorStore:
    """Open an in-memory Qdrant store when `path` is None, or a persisted local folder."""
    if path is None:
        client = QdrantClient(":memory:")
    else:
        path.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(path))
    return VectorStore(client, embedder, collection, include_title=include_title)
