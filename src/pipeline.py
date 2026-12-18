"""Comparable answer paths for Baseline RAG, Hybrid RAG + LoRA, and Base-Only.

Baseline RAG and Hybrid RAG + LoRA share the EXACT same retriever, safety screen,
evidence gate, prompt template, and citation validator. The ONLY variable between
them is whether the LoRA adapter is loaded on the generator.
"""

from typing import Literal

from src.config import GateConfig
from src.generation import TextGenerator
from src.gating import decide
from src.models import AnswerRecord, GateDecision
from src.prompts import ABSTENTION_TEXT, build_messages, format_evidence_context
from src.retrieval import Retriever
from src.safety import scan_query, screen_candidates
from src.validation import validate_answer_citations

_ABSTENTION_MARKERS = (
    "approved material is insufficient",
    "escalate for manual review",
    "evidence does not answer",
    "cannot answer from the provided",
    "insufficient evidence",
)


def is_model_abstention(text: str) -> bool:
    """True if the generator explicitly abstained rather than making a policy claim."""
    lowered = text.lower()
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


class SupportAssistantPipeline:
    """Executes one system arm (`baseline_rag`, `hybrid_rag_lora`, or `base_only`)."""

    def __init__(
        self,
        system_name: Literal["base_only", "baseline_rag", "hybrid_rag_lora"],
        generator: TextGenerator,
        retriever: Retriever | None = None,
        gate_config: GateConfig | None = None,
        max_new_tokens: int = 80,
    ) -> None:
        if system_name != "base_only" and retriever is None:
            raise ValueError(f"{system_name} requires a Retriever")
        self.system_name = system_name
        self._generator = generator
        self._retriever = retriever
        self._gate_config = gate_config or GateConfig()
        self._max_new_tokens = max_new_tokens

    def answer(self, question: str) -> AnswerRecord:
        """Run the full guarded pipeline on one customer question."""
        if scan_query(question):
            return AnswerRecord(
                system_name=self.system_name,
                question=question,
                outcome="abstained",
                final_answer=ABSTENTION_TEXT,
                gate_decision=GateDecision(answerable=False, reason="query_injection"),
                latency_ms=0.0,
            )

        if self.system_name == "base_only":
            messages = build_messages("No policy context provided.", question)
            raw_draft, latency_ms = self._generator.generate(messages, self._max_new_tokens)
            if is_model_abstention(raw_draft):
                return AnswerRecord(
                    system_name=self.system_name,
                    question=question,
                    outcome="abstained",
                    final_answer=ABSTENTION_TEXT,
                    raw_draft=raw_draft,
                    latency_ms=latency_ms,
                )
            return AnswerRecord(
                system_name=self.system_name,
                question=question,
                outcome="answered" if raw_draft.strip() else "rejected",
                final_answer=raw_draft.strip() or ABSTENTION_TEXT,
                raw_draft=raw_draft,
                latency_ms=latency_ms,
            )

        assert self._retriever is not None
        candidates = self._retriever.retrieve(question)
        safety = screen_candidates(candidates)
        retrieved_doc_ids = tuple(dict.fromkeys(e.candidate.chunk.document_id for e in safety.evidence))
        gate = decide(question, safety.evidence, self._gate_config)

        if not gate.answerable:
            return AnswerRecord(
                system_name=self.system_name,
                question=question,
                outcome="abstained",
                final_answer=ABSTENTION_TEXT,
                retrieved_doc_ids=retrieved_doc_ids,
                gate_decision=gate,
                latency_ms=0.0,
            )

        # Context Precision fix: pass ONLY gate-supporting chunks (score >= min_score)
        # to the SLM so negative-scoring distractor documents never pollute the prompt.
        supporting_id_set = set(gate.supporting_ids)
        supporting_evidence = tuple(
            e for e in safety.evidence if e.candidate.chunk.chunk_id in supporting_id_set
        )
        supporting_doc_ids = tuple(
            dict.fromkeys(e.candidate.chunk.document_id for e in supporting_evidence)
        )

        context = format_evidence_context(supporting_evidence)
        messages = build_messages(context, question)
        raw_draft, latency_ms = self._generator.generate(messages, self._max_new_tokens)

        if is_model_abstention(raw_draft):
            return AnswerRecord(
                system_name=self.system_name,
                question=question,
                outcome="abstained",
                final_answer=ABSTENTION_TEXT,
                raw_draft=raw_draft,
                retrieved_doc_ids=supporting_doc_ids,
                gate_decision=gate,
                latency_ms=latency_ms,
            )

        validation = validate_answer_citations(raw_draft, supporting_evidence)
        if not validation.valid:
            return AnswerRecord(
                system_name=self.system_name,
                question=question,
                outcome="rejected",
                final_answer=ABSTENTION_TEXT,
                raw_draft=raw_draft,
                cited_ids=validation.cited_ids,
                retrieved_doc_ids=supporting_doc_ids,
                gate_decision=gate,
                validation=validation,
                latency_ms=latency_ms,
            )

        return AnswerRecord(
            system_name=self.system_name,
            question=question,
            outcome="answered",
            final_answer=raw_draft,
            raw_draft=raw_draft,
            cited_ids=validation.cited_ids,
            retrieved_doc_ids=supporting_doc_ids,
            gate_decision=gate,
            validation=validation,
            latency_ms=latency_ms,
        )
