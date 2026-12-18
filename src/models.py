"""Immutable (frozen) Pydantic data models shared across modules.

Phase 1 defines the three data-layer contracts (Knowledge Base, SFT Training,
Held-Out Evaluation) plus the DataAuditReport produced before training starts.
Later phases extend this module with retrieval, generation, and evaluation models.
"""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

DOCUMENT_ID_PATTERN = r"^[a-z0-9][a-z0-9-]*$"
SHA256_HEX_PATTERN = r"^[0-9a-f]{64}$"


def _not_blank(value: str) -> str:
    """Reject empty or whitespace-only strings without altering the original text."""
    if not value.strip():
        raise ValueError("must not be blank")
    return value


NonBlank = Annotated[str, AfterValidator(_not_blank)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


# ---- Layer 1: Knowledge Base ----


class Document(_Frozen):
    """One approved knowledge-base Markdown file. Chunk offsets index into `text`."""

    document_id: str = Field(pattern=DOCUMENT_ID_PATTERN)
    title: NonBlank
    text: NonBlank
    body_start: int = Field(ge=0)

    @model_validator(mode="after")
    def _has_a_body(self) -> "Document":
        if not self.text[self.body_start :].strip():
            raise ValueError("document has no body text")
        return self

    @property
    def body(self) -> str:
        """The document text after the leading `# Title` line."""
        return self.text[self.body_start :]


class Chunk(_Frozen):
    """A retrievable passage carrying full source provenance."""

    document_id: str = Field(pattern=DOCUMENT_ID_PATTERN)
    title: NonBlank
    chunk_index: int = Field(ge=0)
    n_chunks: int = Field(ge=1)
    text: NonBlank
    char_start: int = Field(ge=0)
    char_end: int
    content_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    safety_flags: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _consistent_position(self) -> "Chunk":
        if self.chunk_index >= self.n_chunks:
            raise ValueError("chunk_index must be smaller than n_chunks")
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self

    @property
    def chunk_id(self) -> str:
        """Stable identifier, e.g. `refunds#0`."""
        return f"{self.document_id}#{self.chunk_index}"

    def index_text(self, include_title: bool) -> str:
        """Text passed to the embedder / lexical index."""
        return f"{self.title}\n{self.text}" if include_title else self.text


class ChunkSummary(_Frozen):
    """Corpus-level chunk statistics for Milestone 1 and the evaluation report."""

    n_documents: int = Field(ge=0)
    n_chunks: int = Field(ge=0)
    min_chars: int = Field(ge=0)
    max_chars: int = Field(ge=0)
    mean_chars: float = Field(ge=0.0)


# ---- Layer 2: Supervised Fine-Tuning Examples ----


class TrainingExample(_Frozen):
    """One auditable instruction example used to train the LoRA adapter."""

    id: NonBlank
    reference_ids: tuple[str, ...] = Field(min_length=1)
    context: NonBlank
    question: NonBlank
    answer: NonBlank

    @model_validator(mode="after")
    def _valid_reference_ids(self) -> "TrainingExample":
        for ref_id in self.reference_ids:
            if not ref_id.strip():
                raise ValueError("reference_ids must not contain blank entries")
        return self


# ---- Layer 3: Held-Out Evaluation Cases ----


class EvalCase(_Frozen):
    """One held-out benchmark case evaluated identically across all systems."""

    id: NonBlank
    question: NonBlank
    expected_sources: tuple[str, ...] = ()
    required_terms: tuple[str, ...] = ()
    forbidden_terms: tuple[str, ...] = ()
    should_abstain: bool

    @model_validator(mode="after")
    def _abstain_contract(self) -> "EvalCase":
        if self.should_abstain and self.expected_sources:
            raise ValueError("unsupported cases (should_abstain=True) must have no expected_sources")
        if not self.should_abstain and not self.expected_sources:
            raise ValueError("supported cases (should_abstain=False) must list expected_sources")
        return self


# ---- Data Audit & Leakage Detection ----


class LeakageMatch(_Frozen):
    """A detected exact or semantic overlap between a training example and an eval case."""

    train_id: NonBlank
    eval_id: NonBlank
    train_question: NonBlank
    eval_question: NonBlank
    similarity: float = Field(ge=-1.0, le=1.0001)
    match_type: Literal["exact", "semantic"]


class DataAuditReport(_Frozen):
    """Auditable summary of the three data layers before training starts."""

    n_documents: int = Field(ge=0)
    document_ids: tuple[str, ...]
    n_train_raw: int = Field(ge=0)
    n_train_clean: int = Field(ge=0)
    n_eval_cases: int = Field(ge=0)
    n_supported: int = Field(ge=0)
    n_unsupported: int = Field(ge=0)
    leakage_threshold: float = Field(ge=0.0, le=1.0)
    leakage_matches: tuple[LeakageMatch, ...] = ()
    auto_excluded_train_ids: tuple[str, ...] = ()
    manual_excluded_train_ids: tuple[str, ...] = ()
    excluded_train_ids: tuple[str, ...] = ()
    filter_applied: bool = True
    passed: bool = True


# ---- Phase 2: Retrieval, Safety, Evidence Gate, Citation Validation ----


class Candidate(_Frozen):
    """One retrieved chunk with its relevance score and producing stage."""

    chunk: Chunk
    score: float
    stage: Literal["dense", "bm25", "fused", "rerank"]


class RetrievalStages(_Frozen):
    """Full retrieval trace across every enabled stage."""

    dense: tuple[Candidate, ...] = ()
    lexical: tuple[Candidate, ...] = ()
    fused: tuple[Candidate, ...] = ()
    reranked: tuple[Candidate, ...] = ()
    final: tuple[Candidate, ...] = ()


class SafetyFinding(_Frozen):
    """One prompt-injection pattern match inside text."""

    rule: NonBlank
    start: int = Field(ge=0)
    end: int = Field(ge=0)


class SafetyEvent(_Frozen):
    """Action taken on a retrieved chunk that triggered a safety rule."""

    chunk_id: NonBlank
    action: Literal["quarantined", "neutralised"]
    rules: tuple[str, ...]


class Evidence(_Frozen):
    """A screened chunk cleared for prompt use."""

    candidate: Candidate
    text: NonBlank


class SafetyResult(_Frozen):
    """Screened evidence survivors plus any quarantine/neutralisation events."""

    evidence: tuple[Evidence, ...] = ()
    events: tuple[SafetyEvent, ...] = ()


class GateDecision(_Frozen):
    """Two-layer evidence gate verdict (score threshold + content-term coverage)."""

    answerable: bool
    reason: Literal["ok", "no_evidence", "low_score", "low_coverage", "query_injection"]
    top_score: float | None = None
    coverage: float | None = None
    supporting_ids: tuple[str, ...] = ()


class ValidationResult(_Frozen):
    """Citation validation verdict on a generated draft."""

    valid: bool
    reason: Literal["ok", "empty_answer", "no_citation", "fabricated_citation"]
    cited_ids: tuple[str, ...] = ()
    fabricated_ids: tuple[str, ...] = ()


# ---- Phase 3: Local PEFT LoRA Training ----


class TrainingSummary(_Frozen):
    """Auditable record of a local LoRA fine-tuning run."""

    base_model: NonBlank
    base_model_revision: NonBlank
    adapter_path: NonBlank
    prompt_format: NonBlank
    target_modules: tuple[str, ...]
    lora_rank: int = Field(ge=1)
    lora_alpha: int = Field(ge=1)
    lora_dropout: float = Field(ge=0.0, lt=1.0)
    max_sequence_length: int = Field(ge=32)
    epochs: int = Field(ge=1)
    learning_rate: float = Field(gt=0.0)
    random_seed: int
    n_train_examples: int = Field(ge=1)
    train_example_ids: tuple[str, ...]
    excluded_train_ids: tuple[str, ...] = ()
    trainable_params: int = Field(ge=1)
    total_params: int = Field(ge=1)
    trainable_pct: float = Field(ge=0.0, le=100.0)
    loss_history: tuple[float, ...]
    duration_s: float = Field(ge=0.0)


# ---- Phase 4: Comparable Answer Paths ----


class AnswerRecord(_Frozen):
    """Structured output of a single query through any system arm."""

    system_name: Literal["base_only", "baseline_rag", "hybrid_rag_lora"]
    question: NonBlank
    outcome: Literal["answered", "abstained", "rejected"]
    final_answer: NonBlank
    raw_draft: str = ""
    cited_ids: tuple[str, ...] = ()
    retrieved_doc_ids: tuple[str, ...] = ()
    gate_decision: GateDecision | None = None
    validation: ValidationResult | None = None
    latency_ms: float = Field(ge=0.0)
