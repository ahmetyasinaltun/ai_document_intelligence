# In-memory stand-ins that let the pipeline be tested without a database.

from __future__ import annotations

import uuid
from collections.abc import Sequence

from app.db.models import DocumentStatus
from app.ingestion.service import EmbeddedChunk, StoredDocument


class InMemoryDocumentRepository:
    """Implements the repository protocol with dictionaries.

    The ingestion service is the part worth testing carefully, and none of its behavior
    depends on SQL. Keeping a fake here means those tests run with no database, which is also
    what CI requires.
    """

    def __init__(self) -> None:
        self.documents: dict[uuid.UUID, StoredDocument] = {}
        self.chunks: dict[uuid.UUID, list[EmbeddedChunk]] = {}
        self.texts: dict[uuid.UUID, str] = {}
        self.status_history: list[tuple[uuid.UUID, DocumentStatus]] = []
        self.by_hash: dict[str, uuid.UUID] = {}

    def find_by_content_hash(self, content_hash: str) -> StoredDocument | None:
        document_id = self.by_hash.get(content_hash)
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
        self.by_hash[content_hash] = document.id
        self.status_history.append((document.id, DocumentStatus.PENDING))
        return document

    def mark_processing(self, document_id: uuid.UUID) -> None:
        self._update(document_id, status=DocumentStatus.PROCESSING, failure_reason=None)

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
            failure_reason=None,
            page_count=page_count,
            chunk_count=len(chunks),
        )

    def get(self, document_id: uuid.UUID) -> StoredDocument | None:
        return self.documents.get(document_id)

    def _update(self, document_id: uuid.UUID, **changes: object) -> None:
        document = self.documents[document_id]
        self.documents[document_id] = document.model_copy(update=changes)
        status = changes.get("status")
        if isinstance(status, DocumentStatus):
            self.status_history.append((document_id, status))
