"""Hybrid retrieval pipeline: Dense (Qdrant) + Lexical (BM25) -> RRF -> Cross-Encoder Rerank."""

from collections.abc import Sequence

from src.config import RetrievalConfig
from src.lexical import BM25Index
from src.models import Candidate, EvalCase, RetrievalStages
from src.reranking import Reranker
from src.vectorstore import VectorStore


def rrf_fuse(rankings: Sequence[Sequence[Candidate]], k: int = 60) -> list[Candidate]:
    """Reciprocal Rank Fusion across heterogeneous rankings without score calibration."""
    points: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    chunks = {}
    for ranking in rankings:
        for rank, candidate in enumerate(ranking, start=1):
            cid = candidate.chunk.chunk_id
            chunks[cid] = candidate.chunk
            points[cid] = points.get(cid, 0.0) + 1.0 / (k + rank)
            best_rank[cid] = min(best_rank.get(cid, rank), rank)
    order = sorted(points, key=lambda cid: (-points[cid], best_rank[cid], cid))
    return [Candidate(chunk=chunks[cid], score=points[cid], stage="fused") for cid in order]


class Retriever:
    """Runs configured retrieval stages cleanly with injectable dependencies for tests."""

    def __init__(
        self,
        config: RetrievalConfig,
        store: VectorStore | None,
        lexical: BM25Index | None,
        reranker: Reranker | None,
    ) -> None:
        if config.dense and store is None:
            raise ValueError("dense retrieval enabled but no VectorStore provided")
        if config.lexical and lexical is None:
            raise ValueError("lexical retrieval enabled but no BM25Index provided")
        if config.rerank and reranker is None:
            raise ValueError("rerank enabled but no Reranker provided")
        self._config = config
        self._store = store
        self._lexical = lexical
        self._reranker = reranker

    def rank(self, query: str) -> RetrievalStages:
        """Execute every enabled retrieval stage and retain full stage traces."""
        pool = self._config.pool
        dense = tuple(self._store.search(query, pool)) if self._config.dense and self._store else ()
        lexical = (
            tuple(self._lexical.search(query, pool))
            if self._config.lexical and self._lexical
            else ()
        )
        fused: tuple[Candidate, ...] = ()
        final = dense or lexical
        if self._config.dense and self._config.lexical:
            fused = tuple(rrf_fuse([dense, lexical], self._config.rrf_k)[:pool])
            final = fused
        reranked: tuple[Candidate, ...] = ()
        if self._reranker is not None and self._config.rerank and final:
            passages = [c.chunk.index_text(self._config.include_title) for c in final]
            scores = self._reranker.score(query, passages)
            order = sorted(range(len(final)), key=lambda i: (-scores[i], i))
            reranked = tuple(
                Candidate(chunk=final[i].chunk, score=scores[i], stage="rerank") for i in order
            )
            final = reranked
        return RetrievalStages(
            dense=dense, lexical=lexical, fused=fused, reranked=reranked, final=final
        )

    def retrieve(self, query: str, top_k: int | None = None) -> list[Candidate]:
        """Return top-k final candidates."""
        k = self._config.top_k if top_k is None else top_k
        return list(self.rank(query).final[:k])


def compute_retrieval_metrics(
    cases: Sequence[EvalCase],
    retrieved_by_case: dict[str, Sequence[Candidate]],
    ks: Sequence[int] = (1, 3),
) -> dict[str, float]:
    """Compute document-level Recall@k, HitRate@k, and MRR on supported cases only."""
    supported = [c for c in cases if not c.should_abstain]
    if not supported:
        return {}

    metrics: dict[str, float] = {}
    for k in ks:
        recalls: list[float] = []
        hits: list[float] = []
        for case in supported:
            top_docs = {cand.chunk.document_id for cand in retrieved_by_case[case.id][:k]}
            expected = set(case.expected_sources)
            recalls.append(len(top_docs & expected) / len(expected))
            hits.append(1.0 if (top_docs & expected) else 0.0)
        metrics[f"recall@{k}"] = round(sum(recalls) / len(recalls), 4)
        metrics[f"hit_rate@{k}"] = round(sum(hits) / len(hits), 4)

    rrs: list[float] = []
    for case in supported:
        expected = set(case.expected_sources)
        seen_docs: list[str] = []
        for cand in retrieved_by_case[case.id]:
            if cand.chunk.document_id not in seen_docs:
                seen_docs.append(cand.chunk.document_id)
        rr = 0.0
        for rank, doc_id in enumerate(seen_docs, start=1):
            if doc_id in expected:
                rr = 1.0 / rank
                break
        rrs.append(rr)
    metrics["mrr"] = round(sum(rrs) / len(rrs), 4)
    return metrics
