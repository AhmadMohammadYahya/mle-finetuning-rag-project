"""Chunking strategies turning Markdown documents into traceable `Chunk` records.

Ported cleanly from Week 20:
- `whole_document`: one chunk per document.
- `fixed`: sliding character windows with character overlap.
- `recursive`: paragraphs first, then sentences, then whitespace-aware word wraps,
  packed up to `max_chars` with optional sentence overlap inside a paragraph.
"""

import hashlib
import re
from collections.abc import Sequence
from typing import NamedTuple

from src.config import ChunkingConfig
from src.models import Chunk, ChunkSummary, Document

Span = tuple[int, int]

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class _Unit(NamedTuple):
    start: int
    end: int
    paragraph: int


def _trim(text: str, start: int, end: int) -> Span:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _whole_document(body: str) -> list[Span]:
    start, end = _trim(body, 0, len(body))
    return [(start, end)] if end > start else []


def _fixed(body: str, window: int, overlap: int) -> list[Span]:
    spans: list[Span] = []
    step = window - overlap
    start = 0
    while start < len(body):
        end = min(start + window, len(body))
        trimmed = _trim(body, start, end)
        if trimmed[1] > trimmed[0]:
            spans.append(trimmed)
        if end == len(body):
            break
        start += step
    return spans


def _split_on(text: str, pattern: re.Pattern[str], start: int, end: int) -> list[Span]:
    pieces: list[Span] = []
    cursor = start
    for match in pattern.finditer(text, start, end):
        pieces.append((cursor, match.start()))
        cursor = match.end()
    pieces.append((cursor, end))
    return [(a, b) for a, b in (_trim(text, x, y) for x, y in pieces) if b > a]


def _hard_wrap(text: str, start: int, end: int, max_chars: int) -> list[Span]:
    spans: list[Span] = []
    while end - start > max_chars:
        window_end = start + max_chars
        cut = next((i for i in range(window_end, start, -1) if text[i].isspace()), window_end)
        spans.append(_trim(text, start, cut))
        start = cut
        while start < end and text[start].isspace():
            start += 1
    if end > start:
        spans.append((start, end))
    return spans


def _units(body: str, max_chars: int) -> list[_Unit]:
    units: list[_Unit] = []
    for paragraph, (p_start, p_end) in enumerate(_split_on(body, _PARAGRAPH_BREAK, 0, len(body))):
        if p_end - p_start <= max_chars:
            units.append(_Unit(p_start, p_end, paragraph))
            continue
        for s_start, s_end in _split_on(body, _SENTENCE_END, p_start, p_end):
            units.extend(
                _Unit(a, b, paragraph) for a, b in _hard_wrap(body, s_start, s_end, max_chars)
            )
    return units


def _next_chunk_start(units: list[_Unit], first: int, last: int, overlap: int, cap: int) -> int:
    nxt = last + 1
    if overlap == 0 or units[nxt].paragraph != units[last].paragraph:
        return nxt
    start = max(nxt - overlap, first + 1)
    while start < nxt and (
        units[start].paragraph != units[nxt].paragraph
        or units[nxt].end - units[start].start > cap
    ):
        start += 1
    return start


def _recursive(body: str, max_chars: int, overlap_sentences: int) -> list[Span]:
    units = _units(body, max_chars)
    spans: list[Span] = []
    first = 0
    while first < len(units):
        last = first
        while last + 1 < len(units) and units[last + 1].end - units[first].start <= max_chars:
            last += 1
        spans.append((units[first].start, units[last].end))
        if last + 1 >= len(units):
            break
        first = _next_chunk_start(units, first, last, overlap_sentences, max_chars)
    return spans


def split_spans(body: str, config: ChunkingConfig) -> list[Span]:
    """Cut `body` into character spans using the configured chunking strategy."""
    if config.strategy == "whole_document":
        return _whole_document(body)
    if config.strategy == "fixed":
        return _fixed(body, config.max_chars, config.overlap_chars)
    return _recursive(body, config.max_chars, config.overlap_sentences)


def chunk_documents(documents: Sequence[Document], config: ChunkingConfig) -> list[Chunk]:
    """Chunk every document while preserving source ID, title, position, and content hash."""
    chunks: list[Chunk] = []
    for doc in documents:
        spans = split_spans(doc.body, config)
        n_chunks = len(spans)
        for idx, (rel_start, rel_end) in enumerate(spans):
            char_start = doc.body_start + rel_start
            char_end = doc.body_start + rel_end
            chunk_text = doc.text[char_start:char_end]
            content_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
            chunks.append(
                Chunk(
                    document_id=doc.document_id,
                    title=doc.title,
                    chunk_index=idx,
                    n_chunks=n_chunks,
                    text=chunk_text,
                    char_start=char_start,
                    char_end=char_end,
                    content_hash=content_hash,
                )
            )
    return chunks


def summarize_chunks(documents: Sequence[Document], chunks: Sequence[Chunk]) -> ChunkSummary:
    """Compute corpus-level chunk length statistics."""
    if not chunks:
        return ChunkSummary(
            n_documents=len(documents),
            n_chunks=0,
            min_chars=0,
            max_chars=0,
            mean_chars=0.0,
        )
    lengths = [len(c.text) for c in chunks]
    return ChunkSummary(
        n_documents=len(documents),
        n_chunks=len(chunks),
        min_chars=min(lengths),
        max_chars=max(lengths),
        mean_chars=round(sum(lengths) / len(lengths), 1),
    )
