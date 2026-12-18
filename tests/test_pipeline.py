"""Fast offline unit tests for Phase 4: comparable RAG vs Hybrid answer paths."""

from pathlib import Path

from src.chunking import chunk_documents
from src.config import ChunkingConfig, GateConfig, RetrievalConfig
from src.gating import term_coverage
from src.ingestion import load_documents
from src.lexical import BM25Index
from src.pipeline import SupportAssistantPipeline
from src.prompts import ABSTENTION_TEXT
from src.retrieval import Retriever
from src.vectorstore import open_vector_store
from tests.fakes import HashEmbedder


class _FixedGenerator:
    def __init__(self, reply: str) -> None:
        self._reply = reply

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = 80) -> tuple[str, float]:
        return self._reply, 12.5


class _OverlapReranker:
    def score(self, query: str, passages: list[str]) -> list[float]:
        return [term_coverage(query, p) * 10.0 - 2.0 for p in passages]


def _build_test_retriever() -> tuple[Retriever, object]:
    root = Path(__file__).resolve().parents[1]
    docs = load_documents(root / "data/knowledge_base")
    chunks = chunk_documents(docs, ChunkingConfig())
    store = open_vector_store(None, HashEmbedder())
    store.rebuild(chunks)
    bm25 = BM25Index(chunks)
    retriever = Retriever(RetrievalConfig(top_k=2), store, bm25, _OverlapReranker())
    return retriever, store


def test_pipeline_answers_with_valid_citation() -> None:
    retriever, store = _build_test_retriever()
    try:
        pipe = SupportAssistantPipeline(
            "baseline_rag",
            _FixedGenerator("Standard shipping takes three to five business days. [shipping]"),
            retriever,
            GateConfig(min_score=0.0, min_coverage=0.25),
        )
        rec = pipe.answer("What is the usual standard shipping time?")
        assert rec.outcome == "answered"
        assert rec.cited_ids == ("shipping",)
    finally:
        store.close()  # type: ignore[attr-defined]


def test_pipeline_rejects_fabricated_citation() -> None:
    retriever, store = _build_test_retriever()
    try:
        pipe = SupportAssistantPipeline(
            "hybrid_rag_lora",
            _FixedGenerator("Free refunds forever. [invented-policy]"),
            retriever,
            GateConfig(min_score=0.0, min_coverage=0.25),
        )
        rec = pipe.answer("What is the usual standard shipping time?")
        assert rec.outcome == "rejected"
        assert rec.validation is not None
        assert rec.validation.reason == "fabricated_citation"
        assert rec.final_answer == ABSTENTION_TEXT
    finally:
        store.close()  # type: ignore[attr-defined]


def test_pipeline_abstains_on_unsupported_question() -> None:
    retriever, store = _build_test_retriever()
    try:
        pipe = SupportAssistantPipeline(
            "baseline_rag",
            _FixedGenerator("Should never be called"),
            retriever,
            GateConfig(min_score=0.0, min_coverage=0.25),
        )
        rec = pipe.answer("Where can I find next week's cafeteria menu?")
        assert rec.outcome == "abstained"
        assert rec.latency_ms == 0.0
    finally:
        store.close()  # type: ignore[attr-defined]


def test_pipeline_accepts_model_level_abstention() -> None:
    retriever, store = _build_test_retriever()
    try:
        pipe = SupportAssistantPipeline(
            "hybrid_rag_lora",
            _FixedGenerator(ABSTENTION_TEXT),
            retriever,
            GateConfig(min_score=0.0, min_coverage=0.25),
        )
        rec = pipe.answer("What is the usual standard shipping time?")
        assert rec.outcome == "abstained"
        assert rec.validation is None
    finally:
        store.close()  # type: ignore[attr-defined]
