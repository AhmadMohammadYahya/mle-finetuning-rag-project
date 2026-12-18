"""Citation validator for Week 21 source-ID citations (`[refunds]`, `[shipping]`, etc.).

Every generated answer must:
1. Be non-empty.
2. Contain at least one bracketed source ID (`[doc_id]` or `[doc_id#chunk]`).
3. Cite ONLY source IDs that were actually retrieved and passed to the model.
"""

import re
from collections.abc import Sequence

from src.models import Evidence, ValidationResult

# Matches `[refunds]`, `[account-security]`, or `[refunds#0]` -> captures `doc_id` before `#`.
_CITATION_RE = re.compile(r"\[([a-z0-9][a-z0-9-]*)(?:#\d+)?\]")


def find_citations(text: str) -> tuple[str, ...]:
    """Distinct source IDs cited in `text`, in order of first appearance."""
    return tuple(dict.fromkeys(_CITATION_RE.findall(text)))


def validate_answer_citations(answer_text: str, evidence: Sequence[Evidence]) -> ValidationResult:
    """Reject empty drafts, uncited drafts, or drafts citing unretrieved sources."""
    if not answer_text.strip():
        return ValidationResult(valid=False, reason="empty_answer")
    cited = find_citations(answer_text)
    if not cited:
        return ValidationResult(valid=False, reason="no_citation")
    allowed_docs = {e.candidate.chunk.document_id for e in evidence}
    fabricated = tuple(doc_id for doc_id in cited if doc_id not in allowed_docs)
    if fabricated:
        return ValidationResult(
            valid=False,
            reason="fabricated_citation",
            cited_ids=cited,
            fabricated_ids=fabricated,
        )
    return ValidationResult(valid=True, reason="ok", cited_ids=cited)
