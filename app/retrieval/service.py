# Turns a question into passages from one document, and decides whether they count as evidence.

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Protocol

from app.db.models import DocumentStatus
from app.embeddings.base import EmbeddingProvider
from app.ingestion.service import StoredDocument
from app.observability import stage
from app.retrieval.models import RetrievalResult, RetrievalStatus, ScoredChunk

MAX_QUERY_LENGTH = 1000


class RetrievalError(Exception):
    """Base class for reasons a search cannot be performed at all."""


class UnknownDocumentError(RetrievalError):
    """The requested document does not exist."""


class DocumentNotSearchableError(RetrievalError):
    """The document exists but has no searchable content yet."""


class InvalidQueryError(RetrievalError):
    """The question was blank, or longer than the system accepts."""


class ChunkSearchRepository(Protocol):
    """Vector search over stored chunks."""

    def search(
        self,
        document_id: uuid.UUID,
        query_vector: list[float],
        limit: int,
    ) -> list[ScoredChunk]: ...


class DocumentLookup(Protocol):
    """Only the part of document storage retrieval needs.

    Kept narrow on purpose: retrieval has no business creating or updating documents, and a
    small interface is trivial to fake in tests.
    """

    def get(self, document_id: uuid.UUID) -> StoredDocument | None: ...


@dataclass
class RetrievalService:
    """Finds the passages of a document that bear on a question.

    The relevance floor is applied here rather than in the database, so the rejected
    candidates and their scores stay visible. A caller can tell the difference between
    "the document does not answer this" and "nothing was searched at all".
    """

    documents: DocumentLookup
    chunks: ChunkSearchRepository
    embeddings: EmbeddingProvider
    top_k: int = 5
    min_relevance_score: float = 0.35

    def search(self, document_id: uuid.UUID, query: str) -> RetrievalResult:
        cleaned = self._validate(query)
        self._require_searchable(document_id)

        with stage("retrieve", document_id=str(document_id)) as measured:
            query_vector = self.embeddings.embed_query(cleaned)
            candidates = self.chunks.search(document_id, query_vector, self.top_k)
            relevant = [chunk for chunk in candidates if chunk.score >= self.min_relevance_score]

            measured["candidates"] = len(candidates)
            measured["relevant"] = len(relevant)
            measured["best_score"] = round(candidates[0].score, 4) if candidates else None

        return RetrievalResult(
            query=cleaned,
            status=self._status(candidates, relevant),
            chunks=relevant,
            top_k=self.top_k,
            min_relevance_score=self.min_relevance_score,
            candidates_considered=len(candidates),
            best_score=max((chunk.score for chunk in candidates), default=None),
        )

    @staticmethod
    def _status(
        candidates: list[ScoredChunk],
        relevant: list[ScoredChunk],
    ) -> RetrievalStatus:
        if not candidates:
            return RetrievalStatus.NO_MATCHES
        if not relevant:
            return RetrievalStatus.LOW_RELEVANCE
        return RetrievalStatus.EVIDENCE_FOUND

    @staticmethod
    def _validate(query: str) -> str:
        cleaned = " ".join(query.split())
        if not cleaned:
            raise InvalidQueryError("The question is empty.")
        if len(cleaned) > MAX_QUERY_LENGTH:
            raise InvalidQueryError(f"The question is longer than {MAX_QUERY_LENGTH} characters.")
        return cleaned

    def _require_searchable(self, document_id: uuid.UUID) -> None:
        document = self.documents.get(document_id)
        if document is None:
            raise UnknownDocumentError(f"No document with id {document_id}.")

        if document.status is not DocumentStatus.READY:
            # Searching a document that is still being ingested would silently return partial
            # results, which is worse than saying it is not ready.
            reason = document.failure_reason or f"Document status is {document.status.value}."
            raise DocumentNotSearchableError(reason)
