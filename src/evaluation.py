"""State-of-the-art deterministic evaluation harness for RAG vs Hybrid RAG + LoRA.

Separates retrieval quality (Recall@k, HitRate@k, MRR) from answer quality:
- Decision accuracy, False-Answer Rate, False-Abstain Rate, Asymmetric Cost (3*FA + FR)
- Boundary-aware required-term coverage (transparent relevance proxy)
- Forbidden-claim detection
- Citation-based faithfulness (retrieved + expected source validity)
- Response-style compliance (concision, directness, citation format; 0.0 on rejections)
- Automated Failure-Mode Taxonomy (axial coding) for systematic error analysis
- Latency (mean and p95 ms)
"""

import math
import re
from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.models import AnswerRecord, EvalCase

_HEDGE_RE = re.compile(
    r"\b(?:perhaps|maybe|might happen|there are several possible|i think|probably)\b",
    re.IGNORECASE,
)


def _contains_term(text: str, term: str) -> bool:
    """Case-insensitive word-boundary phrase check (prevents 'not' matching 'another')."""
    escaped = re.escape(term.strip().lower())
    pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    return re.search(pattern, text.lower()) is not None


def score_required_terms(answer: str, required_terms: Sequence[str], outcome: str) -> float | None:
    """Fraction of required policy terms present in an answered supported case."""
    if not required_terms:
        return None
    if outcome != "answered":
        return 0.0
    hits = sum(1 for term in required_terms if _contains_term(answer, term))
    return round(hits / len(required_terms), 4)


def find_forbidden_terms(answer: str, forbidden_terms: Sequence[str], outcome: str) -> tuple[str, ...]:
    """Return any forbidden policy claims appearing in an answered case."""
    if outcome != "answered" or not forbidden_terms:
        return ()
    return tuple(term for term in forbidden_terms if _contains_term(answer, term))


def score_citation_faithfulness(record: AnswerRecord, case: EvalCase) -> float | None:
    """1.0 if answered with valid retrieved citations pointing to expected sources; else 0.0.

    Returns None on unsupported cases (abstention is evaluated under decision accuracy).
    """
    if case.should_abstain:
        return None
    if record.outcome != "answered":
        return 0.0
    if record.validation is None or not record.validation.valid:
        return 0.0
    expected = set(case.expected_sources)
    cited = set(record.cited_ids)
    return 1.0 if (cited and cited.issubset(expected)) else 0.0


def score_style_compliance(record: AnswerRecord, case: EvalCase, max_words: int = 60) -> float:
    """Score Northstar support style: concise, non-hedging, properly cited (or clean abstention).

    Rejected drafts ALWAYS score 0.0 so a fallback rejection template never inflates style.
    """
    if record.outcome == "rejected":
        return 0.0
    if record.outcome == "abstained":
        return 1.0 if case.should_abstain else 0.0

    # outcome == "answered"
    if case.should_abstain:
        return 0.0

    words = record.final_answer.split()
    concise = 1.0 if 3 <= len(words) <= max_words else 0.0
    direct = 0.0 if _HEDGE_RE.search(record.final_answer) else 1.0
    cited = 1.0 if (record.validation is not None and record.validation.valid) else 0.0
    return round((concise + direct + cited) / 3.0, 4)


def classify_failure_mode(
    record: AnswerRecord,
    case: EvalCase,
    term_coverage: float | None,
    forbidden_hits: tuple[str, ...],
    faithfulness: float | None,
    style_score: float,
) -> str:
    """Assign a single primary axial-coded failure mode for systematic error analysis."""
    if case.should_abstain:
        if record.outcome == "abstained":
            return "pass"
        if record.outcome == "rejected":
            return "rejected_unsupported"
        return "false_answer_near_miss"

    # Supported case
    if record.outcome == "abstained":
        if record.gate_decision is not None and not record.gate_decision.answerable:
            return "false_abstain_gate"
        return "false_abstain_model"
    if record.outcome == "rejected":
        reason = record.validation.reason if record.validation else "unknown"
        return f"rejected_{reason}"
    if forbidden_hits:
        return "forbidden_claim"
    if faithfulness is not None and faithfulness < 1.0:
        return "wrong_source_citation"
    if term_coverage is not None and term_coverage < 1.0:
        return "missing_required_fact"
    if style_score < 1.0:
        return "style_non_compliant"
    return "pass"


class CaseEvalResult(BaseModel):
    """Per-case deterministic evaluation breakdown for one system."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    question: str
    should_abstain: bool
    outcome: str
    decision_correct: bool
    required_term_coverage: float | None
    forbidden_hits: tuple[str, ...]
    citation_faithfulness: float | None
    style_compliance: float
    failure_mode: str
    cited_ids: tuple[str, ...]
    retrieved_doc_ids: tuple[str, ...]
    final_answer: str
    raw_draft: str
    latency_ms: float


class SystemEvalSummary(BaseModel):
    """Aggregate deterministic metrics for one system arm."""

    model_config = ConfigDict(frozen=True)

    system_name: str
    n_cases: int = Field(ge=1)
    n_supported: int = Field(ge=0)
    n_unsupported: int = Field(ge=0)
    decision_accuracy: float
    false_answer_rate: float
    false_abstain_rate: float
    asymmetric_cost: int
    mean_required_term_coverage: float
    forbidden_claim_rate: float
    citation_faithfulness: float
    style_compliance: float
    rejection_rate: float
    mean_latency_ms: float
    p95_latency_ms: float
    failure_mode_counts: dict[str, int]
    per_case: tuple[CaseEvalResult, ...]


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct / 100.0) - 1))
    return round(ordered[idx], 2)


def evaluate_system(
    system_name: str,
    cases: Sequence[EvalCase],
    records_by_case: dict[str, AnswerRecord],
) -> SystemEvalSummary:
    """Score every held-out case deterministically and aggregate system metrics."""
    per_case: list[CaseEvalResult] = []
    supported_terms: list[float] = []
    supported_faith: list[float] = []
    styles: list[float] = []
    latencies: list[float] = []

    false_answers = 0
    false_abstains = 0
    forbidden_cases = 0
    rejections = 0
    n_supported = 0
    n_unsupported = 0

    for case in cases:
        rec = records_by_case[case.id]
        if case.should_abstain:
            n_unsupported += 1
            decision_ok = rec.outcome == "abstained"
            if rec.outcome == "answered":
                false_answers += 1
        else:
            n_supported += 1
            decision_ok = rec.outcome == "answered"
            if rec.outcome != "answered":
                false_abstains += 1

        if rec.outcome == "rejected":
            rejections += 1

        term_cov = score_required_terms(rec.final_answer, case.required_terms, rec.outcome)
        forbidden = find_forbidden_terms(rec.final_answer, case.forbidden_terms, rec.outcome)
        if forbidden:
            forbidden_cases += 1
        faith = score_citation_faithfulness(rec, case)
        style = score_style_compliance(rec, case)
        mode = classify_failure_mode(rec, case, term_cov, forbidden, faith, style)

        if term_cov is not None:
            supported_terms.append(term_cov)
        if faith is not None:
            supported_faith.append(faith)
        styles.append(style)
        latencies.append(rec.latency_ms)

        per_case.append(
            CaseEvalResult(
                case_id=case.id,
                question=case.question,
                should_abstain=case.should_abstain,
                outcome=rec.outcome,
                decision_correct=decision_ok,
                required_term_coverage=term_cov,
                forbidden_hits=forbidden,
                citation_faithfulness=faith,
                style_compliance=style,
                failure_mode=mode,
                cited_ids=rec.cited_ids,
                retrieved_doc_ids=rec.retrieved_doc_ids,
                final_answer=rec.final_answer,
                raw_draft=rec.raw_draft,
                latency_ms=rec.latency_ms,
            )
        )

    n = len(cases)
    correct = sum(1 for r in per_case if r.decision_correct)
    counts = dict(sorted(Counter(r.failure_mode for r in per_case).items()))

    return SystemEvalSummary(
        system_name=system_name,
        n_cases=n,
        n_supported=n_supported,
        n_unsupported=n_unsupported,
        decision_accuracy=round(correct / n, 4),
        false_answer_rate=round(false_answers / n_unsupported, 4) if n_unsupported else 0.0,
        false_abstain_rate=round(false_abstains / n_supported, 4) if n_supported else 0.0,
        asymmetric_cost=3 * false_answers + false_abstains,
        mean_required_term_coverage=round(sum(supported_terms) / len(supported_terms), 4)
        if supported_terms
        else 0.0,
        forbidden_claim_rate=round(forbidden_cases / n_supported, 4) if n_supported else 0.0,
        citation_faithfulness=round(sum(supported_faith) / len(supported_faith), 4)
        if supported_faith
        else 0.0,
        style_compliance=round(sum(styles) / len(styles), 4),
        rejection_rate=round(rejections / n, 4),
        mean_latency_ms=round(sum(latencies) / len(latencies), 2),
        p95_latency_ms=_percentile(latencies, 95.0),
        failure_mode_counts=counts,
        per_case=tuple(per_case),
    )
