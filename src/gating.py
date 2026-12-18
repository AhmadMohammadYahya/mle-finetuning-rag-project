"""Two-layer evidence gate deciding whether retrieved context supports an answer.

Layer 1 (Score gate): best evidence score must reach `min_score`.
Layer 2 (Applicability / coverage gate): supporting passages must contain at least
`min_coverage` of the query's stemmed content terms, catching near-miss questions
that share broad domain vocabulary without matching the specific claim.
"""

from collections.abc import Sequence

from src.config import GateConfig
from src.lexical import tokenize
from src.models import Evidence, GateDecision

# fmt: off
STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "by",
    "for", "with", "from", "as", "into", "about", "than", "then", "so", "is",
    "are", "was", "were", "be", "been", "being", "am", "do", "does", "did", "done",
    "have", "has", "had", "can", "could", "should", "would", "will", "may",
    "might", "must", "shall", "it", "its", "this", "that", "these", "those",
    "there", "here", "i", "me", "my", "we", "our", "you", "your", "they", "their",
    "he", "she", "his", "her", "what", "which", "who", "whom", "whose", "when",
    "where", "why", "how", "also", "not", "no", "yes", "any", "all", "some",
    "more", "most", "other", "such", "only", "own", "same", "too", "very", "just",
    "up", "out", "over", "under", "again", "further", "once", "please", "need",
    "want", "get", "got", "make", "made", "use", "used", "tell", "give", "still",
    "customer", "support",
})
# fmt: on
_SUFFIXES = ("ing", "ed", "es", "s")
_MIN_STEM = 3


def _stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= _MIN_STEM:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > _MIN_STEM:
        word = word[:-1]
    return word


def content_terms(text: str) -> list[str]:
    """Distinct stemmed topic words in order of first appearance."""
    seen: dict[str, None] = {}
    for token in tokenize(text):
        if token not in STOPWORDS:
            seen.setdefault(_stem(token), None)
    return list(seen)


def term_coverage(query: str, passage: str) -> float:
    """Fraction of query content terms present in `passage`."""
    wanted = content_terms(query)
    if not wanted:
        return 0.0
    available = set(content_terms(passage))
    return sum(term in available for term in wanted) / len(wanted)


def decide(query: str, evidence: Sequence[Evidence], config: GateConfig) -> GateDecision:
    """Answer only when top score >= min_score AND content-term coverage >= min_coverage."""
    if not evidence:
        return GateDecision(answerable=False, reason="no_evidence")
    top_score = max(e.candidate.score for e in evidence)
    supporting = [e for e in evidence if e.candidate.score >= config.min_score]
    if not supporting:
        return GateDecision(answerable=False, reason="low_score", top_score=top_score)
    coverage = term_coverage(query, " ".join(e.text for e in supporting))
    return GateDecision(
        answerable=coverage >= config.min_coverage,
        reason="ok" if coverage >= config.min_coverage else "low_coverage",
        top_score=top_score,
        coverage=coverage,
        supporting_ids=tuple(e.candidate.chunk.chunk_id for e in supporting),
    )
