"""Fast offline unit tests for Phase 5: SOTA LLM-as-a-Judge & position-swap bias detection."""

import json

from src.judge import compute_judge_calibration, judge_pairwise_with_swap, judge_pointwise


class _QueuedJudgeClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        return self._responses.pop(0)


def test_pointwise_strips_think_tags_and_validates_schema() -> None:
    raw = '<think>Checking facts...</think> {"reasoning":"Accurate and cited.","faithfulness":5,"relevance":5,"style_actionability":5}'
    res = judge_pointwise(_QueuedJudgeClient([raw]), "Shipping?", "[shipping] 3-5 days", "3-5 days. [shipping]", False)
    assert res.faithfulness == 5
    assert res.relevance == 5


def test_pairwise_detects_consistent_hybrid_win() -> None:
    # Forward: A=baseline, B=hybrid -> picks B. Swapped: A=hybrid, B=baseline -> picks A.
    client = _QueuedJudgeClient([
        json.dumps({"reasoning": "B cites policy cleanly.", "winner": "B"}),
        json.dumps({"reasoning": "A cites policy cleanly.", "winner": "A"}),
    ])
    verdict = judge_pairwise_with_swap(client, "c1", "Q?", "Ctx", "Base", "Hybrid", False)
    assert verdict.final_winner == "hybrid"
    assert verdict.position_bias_detected is False


def test_pairwise_flags_position_bias_when_judge_always_picks_A() -> None:
    # Judge blindly picks "A" in both orders -> inconsistent -> flagged as position bias!
    client = _QueuedJudgeClient([
        json.dumps({"reasoning": "First answer looks fine.", "winner": "A"}),
        json.dumps({"reasoning": "First answer looks fine.", "winner": "A"}),
    ])
    verdict = judge_pairwise_with_swap(client, "c2", "Q?", "Ctx", "Base", "Hybrid", False)
    assert verdict.position_bias_detected is True
    assert verdict.final_winner == "tie_position_bias"


def test_judge_calibration_metrics() -> None:
    cal = compute_judge_calibration(
        reference_pass=[True, True, False, False],
        judge_pass=[True, True, False, True],
    )
    assert cal.agreement == 0.75
    assert cal.tpr == 1.0
    assert cal.tnr == 0.5
    assert cal.cohens_kappa == 0.5
