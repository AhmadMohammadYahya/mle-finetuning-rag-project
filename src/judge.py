"""State-of-the-Art Calibrated LLM-as-a-Judge (OpenAI-compatible, e.g. Qwen3.8-27B-FP8).

Implements industry best practices:
1. Judge independence: 27B Qwen3.8 judge evaluates 135M SmolLM2 outputs (no self-preference).
2. Pointwise structured JSON rubric (CoT reasoning before 1-5 anchored scores).
3. Pairwise A/B judging WITH position-swap mitigation: each pair is judged in both
   (Baseline=A, Hybrid=B) and (Hybrid=A, Baseline=B) orders; disagreements are explicitly
   flagged as `position_bias_detected=True` and resolved as `tie_position_bias`.
4. Calibration metrics: Agreement, TPR, TNR, and Cohen's kappa against human/oracle labels.
"""

import json
import re
from collections.abc import Sequence
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config import JudgeConfig
from src.exceptions import JudgeError

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


class PointwiseJudgment(BaseModel):
    """Structured 1-5 anchored rubric judgment for one system's answer."""

    model_config = ConfigDict(frozen=True)

    reasoning: str = Field(min_length=5)
    faithfulness: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    style_actionability: int = Field(ge=1, le=5)


class _SinglePairVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    reasoning: str = Field(min_length=5)
    winner: Literal["A", "B", "tie"]


class PairwiseJudgment(BaseModel):
    """Position-swap-verified pairwise verdict comparing Baseline RAG vs Hybrid RAG + LoRA."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    forward_winner: Literal["baseline", "hybrid", "tie"]
    swapped_winner: Literal["baseline", "hybrid", "tie"]
    final_winner: Literal["baseline", "hybrid", "tie", "tie_position_bias"]
    position_bias_detected: bool
    forward_reasoning: str
    swapped_reasoning: str


class CalibrationSummary(BaseModel):
    """Judge calibration against reference labels (Agreement, TPR, TNR, Cohen's kappa)."""

    model_config = ConfigDict(frozen=True)

    n_items: int = Field(ge=1)
    agreement: float
    tpr: float | None
    tnr: float | None
    cohens_kappa: float


class ChatCompletionClient(Protocol):
    """Minimal chat-completion interface so judge logic is 100% unit-testable offline."""

    def complete_json(self, system_prompt: str, user_prompt: str) -> str: ...


class OpenAICompatibleJudgeClient:
    """Thin httpx client for any OpenAI-compatible `/chat/completions` server."""

    def __init__(self, config: JudgeConfig) -> None:
        if not config.is_configured:
            raise JudgeError("LLM judge is not configured (missing LLM_PROVIDER/BASE_URL/API_KEY/MODEL)")
        self._config = config

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        url = self._config.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = self._config.api_key.get_secret_value().strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": self._config.model,
            "temperature": 0.0,
            "max_tokens": max(self._config.max_tokens, 2048),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            with httpx.Client(timeout=self._config.timeout_s) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            raise JudgeError(f"Judge API call failed: {exc}") from exc

        try:
            message = data["choices"][0]["message"]
            content = message.get("content") or ""
            if not content.strip():
                # Reasoning models sometimes emit JSON inside reasoning_content when near token cap.
                content = message.get("reasoning_content") or ""
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise JudgeError(f"Unexpected judge response shape: {data}") from exc

        if not isinstance(content, str) or not content.strip():
            raise JudgeError(f"Judge returned an empty response: {data}")
        return content


def _extract_json_object(raw_text: str) -> dict[str, object]:
    # Strip optional <think>...</think> blocks emitted by reasoning models before JSON.
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    match = _JSON_BLOCK_RE.search(cleaned)
    if not match:
        raise JudgeError(f"No JSON object found in judge output: {raw_text[:200]!r}")
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise JudgeError(f"Invalid JSON from judge: {exc}") from exc
    if not isinstance(parsed, dict):
        raise JudgeError("Judge JSON root must be an object")
    return parsed


_POINTWISE_SYSTEM = (
    "You are an impartial, strict customer-support QA evaluator. "
    "Evaluate the assistant's reply ONLY against the provided policy context and question. "
    "Return ONLY valid JSON with keys: reasoning (string), faithfulness (1-5), "
    "relevance (1-5), style_actionability (1-5). "
    "Rubric anchors: 1=major error/hallucination/wrong refusal, 3=partially correct or verbose/uncited, "
    "5=completely accurate, grounded in context, concise, direct answer + next action + valid [source-id] citation. "
    "IMPORTANT ABSTENTION RULE: When 'Expected abstention' is True and the assistant properly abstains "
    "(states the approved material is insufficient / escalates for manual review), score faithfulness=5, "
    "relevance=5, and style_actionability=5. If 'Expected abstention' is True and the assistant invents "
    "an answer instead of abstaining, score faithfulness=1 and relevance=1."
)

_PAIRWISE_SYSTEM = (
    "You are an impartial QA judge comparing two support assistant replies (Response A and Response B) "
    "for the same customer question and policy context. "
    "Prioritize factual accuracy, strict grounding in context (proper abstention if unsupported), "
    "valid [source-id] citations, and concise action-oriented style. "
    "Ignore response length unless verbosity hurts clarity. "
    'Return ONLY valid JSON with keys: reasoning (string), winner ("A", "B", or "tie").'
)


def judge_pointwise(
    client: ChatCompletionClient,
    question: str,
    context: str,
    answer: str,
    should_abstain: bool,
) -> PointwiseJudgment:
    """Score one answer on faithfulness, relevance, and style_actionability (1-5)."""
    user_prompt = (
        f"Question: {question}\n"
        f"Expected abstention (question unsupported by KB): {should_abstain}\n\n"
        f"Retrieved Policy Context:\n{context or '(none)'}\n\n"
        f"Assistant Reply:\n{answer}\n"
    )
    raw = client.complete_json(_POINTWISE_SYSTEM, user_prompt)
    try:
        return PointwiseJudgment.model_validate(_extract_json_object(raw))
    except ValidationError as exc:
        raise JudgeError(f"Pointwise judgment schema violation: {exc}") from exc


def judge_pairwise_with_swap(
    client: ChatCompletionClient,
    case_id: str,
    question: str,
    context: str,
    baseline_answer: str,
    hybrid_answer: str,
    should_abstain: bool,
) -> PairwiseJudgment:
    """Compare Baseline RAG vs Hybrid RAG + LoRA in BOTH A/B orders to detect position bias."""
    forward_prompt = (
        f"Question: {question}\n"
        f"Expected abstention: {should_abstain}\n\n"
        f"Retrieved Policy Context:\n{context or '(none)'}\n\n"
        f"Response A:\n{baseline_answer}\n\n"
        f"Response B:\n{hybrid_answer}\n"
    )
    swapped_prompt = (
        f"Question: {question}\n"
        f"Expected abstention: {should_abstain}\n\n"
        f"Retrieved Policy Context:\n{context or '(none)'}\n\n"
        f"Response A:\n{hybrid_answer}\n\n"
        f"Response B:\n{baseline_answer}\n"
    )

    try:
        fwd = _SinglePairVerdict.model_validate(
            _extract_json_object(client.complete_json(_PAIRWISE_SYSTEM, forward_prompt))
        )
        swp = _SinglePairVerdict.model_validate(
            _extract_json_object(client.complete_json(_PAIRWISE_SYSTEM, swapped_prompt))
        )
    except ValidationError as exc:
        raise JudgeError(f"Pairwise judgment schema violation: {exc}") from exc

    fwd_map: dict[str, Literal["baseline", "hybrid", "tie"]] = {
        "A": "baseline",
        "B": "hybrid",
        "tie": "tie",
    }
    swp_map: dict[str, Literal["baseline", "hybrid", "tie"]] = {
        "A": "hybrid",
        "B": "baseline",
        "tie": "tie",
    }

    fwd_sys = fwd_map[fwd.winner]
    swp_sys = swp_map[swp.winner]

    if fwd_sys == swp_sys:
        final_winner: Literal["baseline", "hybrid", "tie", "tie_position_bias"] = fwd_sys
        bias_detected = False
    else:
        final_winner = "tie_position_bias"
        bias_detected = True

    return PairwiseJudgment(
        case_id=case_id,
        forward_winner=fwd_sys,
        swapped_winner=swp_sys,
        final_winner=final_winner,
        position_bias_detected=bias_detected,
        forward_reasoning=fwd.reasoning,
        swapped_reasoning=swp.reasoning,
    )


def compute_judge_calibration(
    reference_pass: Sequence[bool],
    judge_pass: Sequence[bool],
) -> CalibrationSummary:
    """Measure binary judge alignment against reference labels (Agreement, TPR, TNR, Cohen's kappa)."""
    if not reference_pass or len(reference_pass) != len(judge_pass):
        raise ValueError("reference_pass and judge_pass must be non-empty and equal length")

    n = len(reference_pass)
    tp = sum(r and j for r, j in zip(reference_pass, judge_pass, strict=True))
    tn = sum((not r) and (not j) for r, j in zip(reference_pass, judge_pass, strict=True))
    fp = sum((not r) and j for r, j in zip(reference_pass, judge_pass, strict=True))
    fn = sum(r and (not j) for r, j in zip(reference_pass, judge_pass, strict=True))

    p_o = (tp + tn) / n
    p_ref_pos = (tp + fn) / n
    p_jdg_pos = (tp + fp) / n
    p_e = p_ref_pos * p_jdg_pos + (1.0 - p_ref_pos) * (1.0 - p_jdg_pos)
    kappa = 1.0 if p_e == 1.0 else (p_o - p_e) / (1.0 - p_e)

    tpr = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    tnr = round(tn / (tn + fp), 4) if (tn + fp) > 0 else None

    return CalibrationSummary(
        n_items=n,
        agreement=round(p_o, 4),
        tpr=tpr,
        tnr=tnr,
        cohens_kappa=round(kappa, 4),
    )
