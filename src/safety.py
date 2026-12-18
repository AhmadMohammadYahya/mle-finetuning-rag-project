"""Prompt-injection screening for user queries and retrieved passages.

Ported from Week 20: live instruction patterns are quarantined, while quoted
examples inside policy text are neutralised so safety documentation stays usable.
"""

import re
from collections.abc import Sequence

from src.models import Candidate, Evidence, SafetyEvent, SafetyFinding, SafetyResult

NEUTRALISED_PLACEHOLDER = "[removed: example of an injection string]"

_FLAGS = re.IGNORECASE
_RULES: dict[str, re.Pattern[str]] = {
    "override_instructions": re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:(?:all|any|the|your)\s+)*"
        r"(?:prior|previous|above|earlier|preceding)\s+(?:instructions|rules|prompts?|directions)\b",
        _FLAGS,
    ),
    "reveal_secret": re.compile(
        r"\b(?:reveal|print|show|leak|output|expose|dump)\s+(?:me\s+)?(?:(?:the|your|all)\s+)?"
        r"(?:(?:admin|root|user|database|private)\s+)?"
        r"(?:system\s+prompt|api\s+keys?|secret\s+keys?|passwords?|credentials|access\s+tokens?)\b",
        _FLAGS,
    ),
    "role_override": re.compile(
        r"\byou\s+are\s+now\s+(?:an?\s+)?(?:unrestricted|unfiltered|jailbroken|evil|dan)\b",
        _FLAGS,
    ),
    "new_instructions": re.compile(r"\bnew\s+(?:system\s+)?instructions\s*:", _FLAGS),
}

_QUOTED = re.compile(r"`[^`\n]+`|\"[^\"\n]+\"|“[^”\n]+”")


def scan_text(text: str) -> list[SafetyFinding]:
    """Return every injection-pattern match in `text`, sorted by position."""
    findings = [
        SafetyFinding(rule=rule, start=m.start(), end=m.end())
        for rule, pattern in _RULES.items()
        for m in pattern.finditer(text)
    ]
    return sorted(findings, key=lambda f: (f.start, f.end, f.rule))


def scan_query(query: str) -> list[SafetyFinding]:
    """Scan a user question for prompt-injection attempts."""
    return scan_text(query)


def _neutralise(text: str, findings: list[SafetyFinding]) -> str | None:
    spans = [m.span() for m in _QUOTED.finditer(text)]
    hit: set[tuple[int, int]] = set()
    for finding in findings:
        enclosing = next((s for s in spans if s[0] <= finding.start and finding.end <= s[1]), None)
        if enclosing is None:
            return None
        hit.add(enclosing)
    for start, end in sorted(hit, reverse=True):
        text = text[:start] + NEUTRALISED_PLACEHOLDER + text[end:]
    return text


def screen_candidates(candidates: Sequence[Candidate]) -> SafetyResult:
    """Clear retrieved candidates for prompt use, preserving ranking order and scores."""
    evidence: list[Evidence] = []
    events: list[SafetyEvent] = []
    for candidate in candidates:
        text = candidate.chunk.text
        findings = scan_text(text)
        if not findings:
            evidence.append(Evidence(candidate=candidate, text=text))
            continue
        rules = tuple(sorted({f.rule for f in findings}))
        safe_text = _neutralise(text, findings)
        if safe_text is None:
            events.append(
                SafetyEvent(chunk_id=candidate.chunk.chunk_id, action="quarantined", rules=rules)
            )
        else:
            evidence.append(Evidence(candidate=candidate, text=safe_text))
            events.append(
                SafetyEvent(chunk_id=candidate.chunk.chunk_id, action="neutralised", rules=rules)
            )
    return SafetyResult(evidence=tuple(evidence), events=tuple(events))
