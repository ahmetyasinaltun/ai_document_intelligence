# What a search returns: scored passages, their references, and why the result looks as it does.

from __future__ import annotations

import uuid
from enum import StrEnum

from pydantic import BaseModel, Field

SNIPPET_LENGTH = 240


class RetrievalStatus(StrEnum):
    """Why a search produced what it did.

    The three cases are kept apart because they call for different answers. A document with no
    searchable content is a different problem from a question the document does not cover, and
    both are different from a successful match.
    """

    EVIDENCE_FOUND = "evidence_found"
    LOW_RELEVANCE = "low_relevance"
    NO_MATCHES = "no_matches"


class ScoredChunk(BaseModel):
    """One candidate passage with its similarity to the query.

    ``score`` is cosine similarity against a normalized vector, so 1.0 is identical and 0.0 is
    unrelated. It is the raw measurement, before any relevance floor is applied.
    """

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    index: int = Field(ge=0)
    text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    page_start: int | None = None
    page_end: int | None = None
    score: float

    def as_reference(self) -> SourceReference:
        return SourceReference(
            document_id=self.document_id,
            chunk_id=self.chunk_id,
            page=self.page_start,
            char_start=self.char_start,
            char_end=self.char_end,
            score=self.score,
            snippet=_snippet(self.text),
        )


class SourceReference(BaseModel):
    """A pointer into stored document text, in the one shape the whole system uses.

    Every field describes something that was persisted at ingestion time, so a reader can go
    back to the document and check the claim. Nothing here is derived from a model's output.
    """

    document_id: uuid.UUID
    chunk_id: uuid.UUID
    page: int | None
    char_start: int
    char_end: int
    score: float
    snippet: str


class RetrievalResult(BaseModel):
    """The outcome of one search, including what was rejected.

    ``candidates_considered`` and ``best_score`` are reported even when nothing passed the
    floor. Without them, a low-relevance result is indistinguishable from a broken pipeline.
    """

    query: str
    status: RetrievalStatus
    chunks: list[ScoredChunk]
    top_k: int
    min_relevance_score: float
    candidates_considered: int
    best_score: float | None

    @property
    def has_evidence(self) -> bool:
        return self.status is RetrievalStatus.EVIDENCE_FOUND

    def references(self) -> list[SourceReference]:
        return [chunk.as_reference() for chunk in self.chunks]


def _snippet(text: str) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= SNIPPET_LENGTH:
        return collapsed
    return collapsed[: SNIPPET_LENGTH - 1].rstrip() + "…"
