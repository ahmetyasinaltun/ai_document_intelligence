# Splits an extracted document into overlapping, page-aware chunks with exact source offsets.

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

from app.chunking.token_counter import ApproximateTokenCounter, TokenCounter
from app.config import Settings
from app.ingestion.documents import ExtractedDocument

# Boundaries are tried in this order, so a chunk breaks at the most meaningful place
# available: first between paragraphs, then between sentences, then between words.
_PARAGRAPH_BOUNDARY = re.compile(r"\n\s*\n")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])\s+")
_WORD_BOUNDARY = re.compile(r"\s+")


@dataclass(frozen=True)
class ChunkingConfig:
    """Chunk sizing, expressed in estimated tokens.

    ``max_tokens`` is dictated by the embedding model, not chosen for convenience. The
    default model reads 128 tokens and discards the rest during encoding, without raising
    anything: an oversized chunk embeds fine, stores fine, and quietly never matches on the
    text past the limit. The default of 100 leaves room for the gap between the token
    estimate and the model's own tokenizer, and ``validate_chunking_fits_model`` refuses a
    configuration that would cross the line.

    ``overlap_tokens`` defaults to 20, roughly 20 percent of a chunk. A sentence that
    straddles a boundary would otherwise be retrievable from neither side. A larger overlap
    would inflate storage and let a single passage occupy several top-k slots.

    ``min_tokens`` stops a trailing fragment from becoming a chunk of its own, because a
    very short chunk embeds poorly and produces misleading similarity scores.
    """

    max_tokens: int = 100
    overlap_tokens: int = 20
    min_tokens: int = 15

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.overlap_tokens < 0 or self.min_tokens < 0:
            raise ValueError("overlap_tokens and min_tokens must not be negative")
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap_tokens must be smaller than max_tokens")

    @classmethod
    def from_settings(cls, settings: Settings) -> ChunkingConfig:
        return cls(
            max_tokens=settings.chunk_max_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
            min_tokens=settings.chunk_min_tokens,
        )


class TextChunk(BaseModel):
    """One retrievable passage, addressable back to the exact source text.

    ``char_start`` and ``char_end`` index into the normalized document text, so
    ``document.text[chunk.char_start:chunk.char_end]`` always reproduces ``text``. That
    property is what makes a citation verifiable instead of merely plausible.
    """

    index: int = Field(ge=0)
    text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    token_estimate: int = Field(ge=0)
    page_start: int | None = None
    page_end: int | None = None


@dataclass(frozen=True)
class _Span:
    start: int
    end: int


def chunk_document(
    document: ExtractedDocument,
    config: ChunkingConfig | None = None,
    token_counter: TokenCounter | None = None,
) -> list[TextChunk]:
    """Split a document into chunks. An empty document produces no chunks."""
    resolved_config = config or ChunkingConfig()
    counter = token_counter or ApproximateTokenCounter()

    if document.is_empty:
        return []

    segments = _split_into_segments(document.text, resolved_config, counter)
    if not segments:
        return []

    spans = _group_segments(segments, document.text, resolved_config, counter)
    spans = _merge_undersized_tail(spans, document.text, resolved_config, counter)

    return [_build_chunk(index, span, document, counter) for index, span in enumerate(spans)]


def _build_chunk(
    index: int,
    span: _Span,
    document: ExtractedDocument,
    counter: TokenCounter,
) -> TextChunk:
    text = document.text[span.start : span.end]
    return TextChunk(
        index=index,
        text=text,
        char_start=span.start,
        char_end=span.end,
        token_estimate=counter.count(text),
        page_start=document.page_at(span.start),
        page_end=document.page_at(max(span.start, span.end - 1)),
    )


def _split_into_segments(
    text: str,
    config: ChunkingConfig,
    counter: TokenCounter,
) -> list[_Span]:
    """Break the text down to sentences, the unit chunks are assembled from.

    Sentences are used even when a paragraph would already fit in a chunk. Grouping by whole
    paragraphs would make ``overlap_tokens`` meaningless, because the smallest piece that
    could be carried into the next chunk would be an entire paragraph regardless of the
    configured budget.
    """
    segments: list[_Span] = []
    for paragraph in _split_on(text, _PARAGRAPH_BOUNDARY, _Span(0, len(text))):
        for sentence in _split_on(text, _SENTENCE_BOUNDARY, paragraph):
            _split_oversized(text, sentence, config, counter, segments)
    return segments


def _split_oversized(
    text: str,
    span: _Span,
    config: ChunkingConfig,
    counter: TokenCounter,
    output: list[_Span],
) -> None:
    """Keep splitting a sentence that alone would not fit inside a chunk."""
    if counter.count(text[span.start : span.end]) <= config.max_tokens:
        output.append(span)
        return

    words = _split_on(text, _WORD_BOUNDARY, span)
    if len(words) > 1:
        for word in words:
            _split_oversized(text, word, config, counter, output)
        return

    # A single run with no usable whitespace, such as a long identifier or a table row
    # exported without spaces. Cutting by character count is the only remaining option.
    output.extend(_split_by_length(text, span, config, counter))


def _split_by_length(
    text: str,
    span: _Span,
    config: ChunkingConfig,
    counter: TokenCounter,
) -> list[_Span]:
    whole = text[span.start : span.end]
    tokens = counter.count(whole) or 1
    characters_per_token = max(1, len(whole) // tokens)
    window = max(1, config.max_tokens * characters_per_token)

    return [
        _Span(offset, min(offset + window, span.end))
        for offset in range(span.start, span.end, window)
    ]


def _split_on(text: str, pattern: re.Pattern[str], span: _Span) -> list[_Span]:
    """Split ``span`` at every match of ``pattern``, dropping separators and empty pieces."""
    pieces: list[_Span] = []
    cursor = span.start

    for match in pattern.finditer(text, span.start, span.end):
        if match.start() > cursor:
            pieces.append(_Span(cursor, match.start()))
        cursor = match.end()

    if cursor < span.end:
        pieces.append(_Span(cursor, span.end))

    trimmed: list[_Span] = []
    for piece in pieces:
        candidate = _trim(text, piece)
        if candidate is not None:
            trimmed.append(candidate)
    return trimmed


def _trim(text: str, span: _Span) -> _Span | None:
    start, end = span.start, span.end
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return _Span(start, end) if start < end else None


def _group_segments(
    segments: list[_Span],
    text: str,
    config: ChunkingConfig,
    counter: TokenCounter,
) -> list[_Span]:
    """Greedily fill chunks, carrying a tail of segments forward as the overlap.

    A candidate chunk is always measured as the text that would actually be stored, from the
    first segment to the last. Summing the segments separately would undercount the
    separators between them and let a chunk drift past the model limit.
    """
    chunks: list[_Span] = []
    current: list[_Span] = []

    for segment in segments:
        if current and _tokens_between(current[0], segment, text, counter) > config.max_tokens:
            chunks.append(_Span(current[0].start, current[-1].end))
            current = _overlap_tail(current, text, config, counter)

            # The carried-over tail plus the incoming segment can still overflow, so shed
            # overlap from the front until the next chunk fits.
            while (
                current and _tokens_between(current[0], segment, text, counter) > config.max_tokens
            ):
                current.pop(0)

        current.append(segment)

    if current:
        chunks.append(_Span(current[0].start, current[-1].end))

    return chunks


def _tokens_between(first: _Span, last: _Span, text: str, counter: TokenCounter) -> int:
    return counter.count(text[first.start : last.end])


def _overlap_tail(
    current: list[_Span],
    text: str,
    config: ChunkingConfig,
    counter: TokenCounter,
) -> list[_Span]:
    """Pick the longest trailing run of segments that fits in the overlap budget.

    The first segment is never carried forward. An overlap covering the whole chunk would
    stop the cursor from advancing and repeat the same content indefinitely.
    """
    if config.overlap_tokens == 0:
        return []

    tail: list[_Span] = []
    for index in range(len(current) - 1, 0, -1):
        candidate = current[index:]
        if _tokens_between(candidate[0], candidate[-1], text, counter) > config.overlap_tokens:
            break
        tail = candidate

    return list(tail)


def _merge_undersized_tail(
    chunks: list[_Span],
    text: str,
    config: ChunkingConfig,
    counter: TokenCounter,
) -> list[_Span]:
    """Fold a too-small final chunk into its predecessor.

    The two chunks already overlap, so merging only extends the previous end offset.
    """
    if len(chunks) < 2 or config.min_tokens == 0:
        return chunks

    last = chunks[-1]
    if counter.count(text[last.start : last.end]) >= config.min_tokens:
        return chunks

    merged = _Span(chunks[-2].start, last.end)
    return [*chunks[:-2], merged]
