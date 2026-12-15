# Drives a document from upload to stored, embedded chunks, one explicit stage at a time.

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from typing import Protocol

from pydantic import BaseModel

from app.chunking.chunker import ChunkingConfig, TextChunk, chunk_document
from app.db.models import DocumentStatus
from app.embeddings.base import EmbeddingProvider
from app.ingestion.documents import ExtractedDocument
from app.ingestion.errors import IngestionError
from app.ingestion.extraction import extract_document
from app.observability import stage

# Embeddings are sent in batches so a long document does not become a single oversized call.
EMBEDDING_BATCH_SIZE = 32


class StoredDocument(BaseModel):
    """What the application knows about a document, independent of how it is persisted."""

    id: uuid.UUID
    filename: str
    content_type: str
    byte_size: int
    status: DocumentStatus
    page_count: int | None = None
    chunk_count: int = 0
    failure_reason: str | None = None
    created_at: datetime | None = None


@dataclass(frozen=True)
class EmbeddedChunk:
    """A chunk together with the vector that will be searched."""

    chunk: TextChunk
    embedding: list[float]


class DocumentRepository(Protocol):
    """Persistence needed by ingestion, kept behind an interface.

    The service is the part worth testing carefully, and it should be testable without a
    database. That is the whole reason this boundary exists.
    """

    def find_by_content_hash(self, content_hash: str) -> StoredDocument | None: ...

    def create(
        self,
        *,
        content_hash: str,
        filename: str,
        content_type: str,
        byte_size: int,
    ) -> StoredDocument: ...

    def mark_processing(self, document_id: uuid.UUID) -> None: ...

    def mark_failed(self, document_id: uuid.UUID, reason: str) -> None: ...

    def store_extraction(
        self,
        document_id: uuid.UUID,
        *,
        text: str,
        page_count: int | None,
        chunks: Sequence[EmbeddedChunk],
    ) -> None: ...

    def get(self, document_id: uuid.UUID) -> StoredDocument | None: ...

    def get_text(self, document_id: uuid.UUID) -> str | None:
        """The normalized text that every chunk's character offsets point into."""
        ...


@dataclass
class DocumentIngestionService:
    """Coordinates extraction, chunking and embedding for one document.

    Uploaded bytes are never written to disk. They are parsed in memory and only the extracted
    text is stored, which removes path traversal and unsafe filenames as a class of problem.
    """

    repository: DocumentRepository
    embeddings: EmbeddingProvider
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)

    def register(
        self,
        data: bytes,
        *,
        filename: str,
        content_type: str,
    ) -> tuple[StoredDocument, bool]:
        """Record an upload and report whether it is new.

        A repeated upload of the same bytes returns the existing document instead of parsing
        and embedding it again.
        """
        content_hash = sha256(data).hexdigest()

        existing = self.repository.find_by_content_hash(content_hash)
        if existing is not None:
            return existing, False

        document = self.repository.create(
            content_hash=content_hash,
            filename=filename,
            content_type=content_type,
            byte_size=len(data),
        )
        return document, True

    def process(self, document_id: uuid.UUID, data: bytes, *, content_type: str) -> None:
        """Run the pipeline for a registered document.

        Failures are recorded on the document rather than raised, because this runs in the
        background: there is no request left to return an error to. The document ends in
        ``failed`` with a reason the caller can read back.
        """
        self.repository.mark_processing(document_id)

        try:
            with stage("extract", document_id=str(document_id)) as measured:
                extracted = extract_document(data, content_type=content_type)
                measured["page_count"] = len(extracted.pages)
                measured["character_count"] = len(extracted.text)

            with stage("chunk", document_id=str(document_id)) as measured:
                chunks = chunk_document(extracted, self.chunking)
                measured["chunk_count"] = len(chunks)

            with stage("embed", document_id=str(document_id)) as measured:
                embedded = self._embed(chunks)
                measured["vector_count"] = len(embedded)

            with stage("persist", document_id=str(document_id)) as measured:
                self.repository.store_extraction(
                    document_id,
                    text=extracted.text,
                    page_count=self._page_count(extracted),
                    chunks=embedded,
                )
                measured["chunk_count"] = len(embedded)

        except IngestionError as error:
            # Expected, explainable failures: unsupported format, unreadable file, no text.
            self.repository.mark_failed(document_id, str(error))
        except Exception as error:
            self.repository.mark_failed(document_id, f"Unexpected {type(error).__name__}")
            raise

    def _embed(self, chunks: Sequence[TextChunk]) -> list[EmbeddedChunk]:
        embedded: list[EmbeddedChunk] = []

        for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
            batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
            vectors = self.embeddings.embed_passages([chunk.text for chunk in batch])
            embedded.extend(
                EmbeddedChunk(chunk=chunk, embedding=vector)
                for chunk, vector in zip(batch, vectors, strict=True)
            )

        return embedded

    @staticmethod
    def _page_count(document: ExtractedDocument) -> int | None:
        return len(document.pages) or None
