"""Shared prompt serialization for BOTH LoRA training and RAG inference.

Keeping training and inference on the exact same chat messages and `[doc_id]`
evidence format eliminates train-serve skew.
"""

from collections.abc import Sequence

from src.models import Evidence

SYSTEM_PROMPT = (
    "You are the Northstar customer-support assistant. "
    "Answer only from the provided approved policy context. "
    "Start with the direct answer, then state the next action concisely. "
    "Cite every policy claim with its source ID in square brackets, such as [refunds]. "
    "If the context does not answer the question, reply exactly: "
    "The approved material is insufficient. Escalate for manual review."
)

ABSTENTION_TEXT = "The approved material is insufficient. Escalate for manual review."

PROMPT_FORMAT_NAME = "smollm2_chat_template_v1"


def format_evidence_context(evidence: Sequence[Evidence]) -> str:
    """Serialize screened retrieved chunks into `[doc_id] text` lines matching SFT context."""
    lines = [f"[{item.candidate.chunk.document_id}] {item.text.strip()}" for item in evidence]
    return "\n".join(lines)


def build_user_prompt(context: str, question: str) -> str:
    """Combine policy context and question into one structured user turn."""
    return f"Policy context:\n{context.strip()}\n\nQuestion:\n{question.strip()}"


def build_messages(
    context: str,
    question: str,
    answer: str | None = None,
) -> list[dict[str, str]]:
    """Build native chat messages for `tokenizer.apply_chat_template`."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(context, question)},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer.strip()})
    return messages
