"""Fast offline unit tests for Phase 3: prompt formatting and response-only loss masking (-100)."""

import pytest

from src.exceptions import TrainingError
from src.models import TrainingExample
from src.prompts import build_messages
from src.training import tokenize_sft_example


class _FakeChatTokenizer:
    """Minimal word-level chat tokenizer for fast offline masking tests."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert tokenize is False
        parts = [f"<{m['role']}> {m['content']} </{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return " ".join(parts)

    def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[int]]:
        tokens = text.split()
        return {"input_ids": [abs(hash(tok)) % 10000 + 1 for tok in tokens]}


def test_only_assistant_answer_tokens_are_supervised() -> None:
    ex = TrainingExample(
        id="train-test-01",
        reference_ids=("refunds",),
        context="[refunds] Refunds within 30 calendar days.",
        question="Can I get a refund after 10 days?",
        answer="Yes, within 30 days. [refunds]",
    )
    tok = _FakeChatTokenizer()
    encoded = tokenize_sft_example(tok, ex, max_sequence_length=256)

    assert encoded.n_prompt_tokens > 0
    assert encoded.n_answer_tokens > 0
    assert len(encoded.input_ids) == encoded.n_prompt_tokens + encoded.n_answer_tokens
    # Every prompt token MUST be masked to -100
    assert all(lbl == -100 for lbl in encoded.labels[: encoded.n_prompt_tokens])
    # Every assistant token MUST match input_ids (supervised!)
    assert encoded.labels[encoded.n_prompt_tokens :] == encoded.input_ids[encoded.n_prompt_tokens :]


def test_truncation_is_rejected_before_training() -> None:
    ex = TrainingExample(
        id="train-long-01",
        reference_ids=("refunds",),
        context="[refunds] Refunds within 30 calendar days.",
        question="Can I get a refund?",
        answer="Yes. [refunds]",
    )
    tok = _FakeChatTokenizer()
    with pytest.raises(TrainingError, match="max_sequence_length"):
        tokenize_sft_example(tok, ex, max_sequence_length=10)


def test_build_messages_structure() -> None:
    msgs = build_messages("[shipping] 3-5 days.", "How long?")
    assert [m["role"] for m in msgs] == ["system", "user"]
    msgs_with_ans = build_messages("[shipping] 3-5 days.", "How long?", "3-5 days. [shipping]")
    assert [m["role"] for m in msgs_with_ans] == ["system", "user", "assistant"]
