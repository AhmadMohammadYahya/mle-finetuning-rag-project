"""Fast offline unit tests for Phase 5: deterministic SOTA evaluation metrics & failure taxonomy."""

from src.evaluation import (
    classify_failure_mode,
    evaluate_system,
    find_forbidden_terms,
    score_required_terms,
    score_style_compliance,
)
from src.models import AnswerRecord, EvalCase, ValidationResult
from src.prompts import ABSTENTION_TEXT


def test_required_terms_uses_word_boundaries() -> None:
    # 'not' must NOT match inside 'another'
    assert score_required_terms("Check another option.", ["not"], "answered") == 0.0
    assert score_required_terms("A partial refund is not available.", ["not"], "answered") == 1.0


def test_rejected_draft_never_gets_style_credit() -> None:
    case = EvalCase(
        id="e1",
        question="Standard shipping?",
        expected_sources=("shipping",),
        required_terms=("three to five business days",),
        should_abstain=False,
    )
    rec = AnswerRecord(
        system_name="baseline_rag",
        question=case.question,
        outcome="rejected",
        final_answer=ABSTENTION_TEXT,
        raw_draft="Three to five business days.",
        validation=ValidationResult(valid=False, reason="no_citation"),
        latency_ms=10.0,
    )
    assert score_style_compliance(rec, case) == 0.0
    assert classify_failure_mode(rec, case, 0.0, (), 0.0, 0.0) == "rejected_no_citation"


def test_evaluate_system_computes_asymmetric_cost_and_taxonomy() -> None:
    c_sup = EvalCase(
        id="e-sup",
        question="Usual standard shipping time?",
        expected_sources=("shipping",),
        required_terms=("three to five business days",),
        forbidden_terms=("10 days",),
        should_abstain=False,
    )
    c_unsup = EvalCase(
        id="e-unsup",
        question="Bank chargeback days?",
        expected_sources=(),
        should_abstain=True,
    )
    records = {
        "e-sup": AnswerRecord(
            system_name="hybrid_rag_lora",
            question=c_sup.question,
            outcome="answered",
            final_answer="Standard shipping takes three to five business days. [shipping]",
            raw_draft="Standard shipping takes three to five business days. [shipping]",
            cited_ids=("shipping",),
            retrieved_doc_ids=("shipping",),
            validation=ValidationResult(valid=True, reason="ok", cited_ids=("shipping",)),
            latency_ms=120.0,
        ),
        "e-unsup": AnswerRecord(
            system_name="hybrid_rag_lora",
            question=c_unsup.question,
            outcome="answered",
            final_answer="Three business days. [refunds]",
            raw_draft="Three business days. [refunds]",
            cited_ids=("refunds",),
            retrieved_doc_ids=("refunds",),
            validation=ValidationResult(valid=True, reason="ok", cited_ids=("refunds",)),
            latency_ms=110.0,
        ),
    }
    summary = evaluate_system("hybrid_rag_lora", [c_sup, c_unsup], records)
    assert summary.decision_accuracy == 0.5
    assert summary.false_answer_rate == 1.0
    assert summary.false_abstain_rate == 0.0
    assert summary.asymmetric_cost == 3
    assert summary.failure_mode_counts == {"false_answer_near_miss": 1, "pass": 1}
    assert find_forbidden_terms("Takes 10 days.", ["10 days"], "answered") == ("10 days",)
