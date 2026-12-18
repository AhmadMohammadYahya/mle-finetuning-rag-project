"""In-memory Okapi BM25 lexical index (Lucene-style positive IDF)."""

import math
import re
from collections import Counter
from collections.abc import Sequence

from src.models import Candidate, Chunk

K1 = 1.5
B = 0.75

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens so numbers like `24`, `30`, and `45` match exactly."""
    return _TOKEN.findall(text.lower())


class BM25Index:
    """Scores chunks by exact term overlap with the query, weighting rarer terms higher."""

    def __init__(self, chunks: Sequence[Chunk], *, include_title: bool = True) -> None:
        if not chunks:
            raise ValueError("BM25Index requires at least one chunk")
        self._chunks = list(chunks)
        self._counts = [Counter(tokenize(c.index_text(include_title))) for c in self._chunks]
        self._lengths = [sum(counts.values()) for counts in self._counts]
        self._avg_length = sum(self._lengths) / len(self._lengths)

        doc_freq: Counter[str] = Counter()
        for counts in self._counts:
            doc_freq.update(counts.keys())
        n = len(self._chunks)
        self._idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def search(self, query: str, top_k: int) -> list[Candidate]:
        """Return up to `top_k` chunks with positive BM25 overlap, highest score first."""
        terms = set(tokenize(query))
        scored: list[tuple[float, int]] = []
        for pos, counts in enumerate(self._counts):
            norm = 1 - B + B * self._lengths[pos] / self._avg_length
            score = 0.0
            for term in terms & counts.keys():
                freq = counts[term]
                score += self._idf[term] * freq * (K1 + 1) / (freq + K1 * norm)
            if score > 0:
                scored.append((score, pos))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            Candidate(chunk=self._chunks[pos], score=score, stage="bm25")
            for score, pos in scored[:top_k]
        ]
