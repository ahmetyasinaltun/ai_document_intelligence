# SQL-backed storage: the document repository ingestion uses, and the search retrieval uses.

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.db.models import ChunkRecord, DocumentRecord, DocumentStatus
from app.ingestion.service import EmbeddedChunk, StoredDocument
from app.retrieval.models import ScoredChunk


class SqlDocumentRepository:
    """Persists documents and chunks in PostgreSQL.

    Each method runs in its own short transaction. Ingestion happens in the background, so
    holding one transaction open across extraction, chunking and embedding would keep a
    connection and row locks busy for the entire duration.
    """

    def __init__(self, session_factory: Callable[[], Session]) -> None:
        self._session_factory = session_factory

    def find_by_content_hash(self, content_hash: str) -> StoredDocument | None:
        with self._session_factory() as session:
            record = session.scalar(
                select(DocumentRecord).where(DocumentRecord.content_hash == content_hash)
            )
            return self._to_domain(session, record)

    def create(
        self,
        *,
        content_hash: str,
        filename: str,
        content_type: str,
        byte_size: int,
    ) -> StoredDocument:
        with self._session_factory() as session:
            record = DocumentRecord(
                id=uuid.uuid4(),
                content_hash=content_hash,
                filename=filename,
                content_type=content_type,
                byte_size=byte_size,
                text="",
                status=DocumentStatus.PENDING,
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            stored = self._to_domain(session, record)

        if stored is None:
            raise LookupError("The document disappeared immediately after being created.")
        return stored

    def mark_processing(self, document_id: uuid.UUID) -> None:
        self._set_status(document_id, DocumentStatus.PROCESSING, failure_reason=None)

    def mark_failed(self, document_id: uuid.UUID, reason: str) -> None:
        self._set_status(document_id, DocumentStatus.FAILED, failure_reason=reason)

    def store_extraction(
        self,
        document_id: uuid.UUID,
        *,
        text: str,
        page_count: int | None,
        chunks: Sequence[EmbeddedChunk],
    ) -> None:
        with self._session_factory() as session:
            record = session.get(DocumentRecord, document_id)
            if record is None:
                raise LookupError(f"Document {document_id} no longer exists.")

            # Re-processing replaces the previous result instead of accumulating chunks.
            session.execute(delete(ChunkRecord).where(ChunkRecord.document_id == document_id))

            session.add_all(
                ChunkRecord(
                    id=uuid.uuid4(),
                    document_id=document_id,
                    index=embedded.chunk.index,
                    text=embedded.chunk.text,
                    char_start=embedded.chunk.char_start,
                    char_end=embedded.chunk.char_end,
                    page_start=embedded.chunk.page_start,
                    page_end=embedded.chunk.page_end,
                    token_estimate=embedded.chunk.token_estimate,
                    embedding=embedded.embedding,
                )
                for embedded in chunks
            )

            record.text = text
            record.page_count = page_count
            record.status = DocumentStatus.READY
            record.failure_reason = None
            session.commit()

    def get(self, document_id: uuid.UUID) -> StoredDocument | None:
        with self._session_factory() as session:
            return self._to_domain(session, session.get(DocumentRecord, document_id))

    def get_text(self, document_id: uuid.UUID) -> str | None:
        with self._session_factory() as session:
            return session.scalar(
                select(DocumentRecord.text).where(DocumentRecord.id == document_id)
            )

    def _set_status(
        self,
        document_id: uuid.UUID,
        status: DocumentStatus,
        *,
        failure_reason: str | None,
    ) -> None:
        with self._session_factory() as session:
            record = session.get(DocumentRecord, document_id)
            if record is None:
                raise LookupError(f"Document {document_id} no longer exists.")
            record.status = status
            record.failure_reason = failure_reason
            session.commit()

    @staticmethod
    def _to_domain(session: Session, record: DocumentRecord | None) -> StoredDocument | None:
        if record is None:
            return None

        chunk_count = session.scalar(
            select(func.count())
            .select_from(ChunkRecord)
            .where(ChunkRecord.document_id == record.id)
        )

        return StoredDocument(
            id=record.id,
            filename=record.filename,
            content_type=record.content_type,
            byte_size=record.byte_size,
            status=record.status,
            page_count=record.page_count,
            chunk_count=chunk_count or 0,
            failure_reason=record.failure_reason,
            created_at=record.created_at,
        )


class SqlChunkSearchRepository:
    """Nearest-neighbour search over the chunks of one document.

    Ordering by cosine distance is what the HNSW index on the embedding column is built for.
    Distance is converted to similarity here so the rest of the system compares scores where
    larger means closer, which is the direction every threshold is written in.
    """

    def __init__(self, session_factory: Callable[[], Session]) -> None:
        self._session_factory = session_factory

    def search(
        self,
        document_id: uuid.UUID,
        query_vector: list[float],
        limit: int,
    ) -> list[ScoredChunk]:
        distance = ChunkRecord.embedding.cosine_distance(query_vector)

        with self._session_factory() as session:
            rows = session.execute(
                select(ChunkRecord, distance.label("distance"))
                .where(ChunkRecord.document_id == document_id)
                .order_by(distance)
                .limit(limit)
            ).all()

        return [
            ScoredChunk(
                chunk_id=record.id,
                document_id=record.document_id,
                index=record.index,
                text=record.text,
                char_start=record.char_start,
                char_end=record.char_end,
                page_start=record.page_start,
                page_end=record.page_end,
                score=1.0 - float(chunk_distance),
            )
            for record, chunk_distance in rows
        ]
