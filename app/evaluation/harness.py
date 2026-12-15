# Runs the real pipeline over the evaluation set in memory, with no database involved.

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field

from app.chunking.chunker import ChunkingConfig
from app.db.models import DocumentStatus
from app.embeddings.base import EmbeddingProvider
from app.evaluation.dataset import EvaluationDocument
from app.ingestion.service import (
    DocumentIngestionService,
    EmbeddedChunk,
    StoredDocument,
)
from app.retrieval.models import ScoredChunk


@dataclass
class InMemoryIndex:
    """Stores documents and chunks in process, and searches them by brute force.

    The measurement here is retrieval quality, not index performance, and the evaluation set is
    small enough that scanning every chunk is exact. Vectors are normalized, so the dot product
    is the cosine similarity that pgvector would order by. Keeping the database out means the
    evaluation can be re-run after any change without infrastructure.
    """

    documents: dict[uuid.UUID, StoredDocument] = field(default_factory=dict)
    chunks: dict[uuid.UUID, list[EmbeddedChunk]] = field(default_factory=dict)
    texts: dict[uuid.UUID, str] = field(default_factory=dict)
    _by_hash: dict[str, uuid.UUID] = field(default_factory=dict)

    def find_by_content_hash(self, content_hash: str) -> StoredDocument | None:
        document_id = self._by_hash.get(content_hash)
        return self.documents.get(document_id) if document_id else None

    def create(
        self,
        *,
        content_hash: str,
        filename: str,
        content_type: str,
        byte_size: int,
    ) -> StoredDocument:
        document = StoredDocument(
            id=uuid.uuid4(),
            filename=filename,
            content_type=content_type,
            byte_size=byte_size,
            status=DocumentStatus.PENDING,
        )
        self.documents[document.id] = document
        self._by_hash[content_hash] = document.id
        return document

    def mark_processing(self, document_id: uuid.UUID) -> None:
        self._update(document_id, status=DocumentStatus.PROCESSING)

    def mark_failed(self, document_id: uuid.UUID, reason: str) -> None:
        self._update(document_id, status=DocumentStatus.FAILED, failure_reason=reason)

    def store_extraction(
        self,
        document_id: uuid.UUID,
        *,
        text: str,
        page_count: int | None,
        chunks: Sequence[EmbeddedChunk],
    ) -> None:
        self.texts[document_id] = text
        self.chunks[document_id] = list(chunks)
        self._update(
            document_id,
            status=DocumentStatus.READY,
            page_count=page_count,
            chunk_count=len(chunks),
        )

    def get(self, document_id: uuid.UUID) -> StoredDocument | None:
        return self.documents.get(document_id)

    def get_text(self, document_id: uuid.UUID) -> str | None:
        if document_id not in self.documents:
            return None
        return self.texts.get(document_id, "")

    def search(
        self,
        document_id: uuid.UUID,
        query_vector: list[float],
        limit: int,
    ) -> list[ScoredChunk]:
        scored = [
            ScoredChunk(
                chunk_id=uuid.uuid4(),
                document_id=document_id,
                index=item.chunk.index,
                text=item.chunk.text,
                char_start=item.chunk.char_start,
                char_end=item.chunk.char_end,
                page_start=item.chunk.page_start,
                page_end=item.chunk.page_end,
                score=sum(a * b for a, b in zip(query_vector, item.embedding, strict=True)),
            )
            for item in self.chunks.get(document_id, [])
        ]
        scored.sort(key=lambda chunk: chunk.score, reverse=True)
        return scored[:limit]

    def _update(self, document_id: uuid.UUID, **changes: object) -> None:
        self.documents[document_id] = self.documents[document_id].model_copy(update=changes)


def ingest_all(
    documents: list[EvaluationDocument],
    embeddings: EmbeddingProvider,
    chunking: ChunkingConfig,
) -> tuple[InMemoryIndex, dict[str, uuid.UUID]]:
    """Run the real ingestion pipeline over the evaluation documents."""
    index = InMemoryIndex()
    service = DocumentIngestionService(
        repository=index,
        embeddings=embeddings,
        chunking=chunking,
    )

    identifiers: dict[str, uuid.UUID] = {}
    for document in documents:
        payload = document.text.encode("utf-8")
        stored, _ = service.register(payload, filename=document.filename, content_type="text/plain")
        service.process(stored.id, payload, content_type="text/plain")
        identifiers[document.id] = stored.id

    return index, identifiers
