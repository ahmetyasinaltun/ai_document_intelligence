# Tests the ingestion pipeline end to end, with an in-memory repository and no network.

from __future__ import annotations

import uuid

import pytest

from app.chunking.chunker import ChunkingConfig
from app.db.models import DocumentStatus
from app.embeddings.hashing import HashingEmbedder
from app.ingestion.service import DocumentIngestionService
from tests.fakes import InMemoryDocumentRepository
from tests.fixtures.pdf_builder import build_pdf

TEXT_TYPE = "text/plain"
PDF_TYPE = "application/pdf"


@pytest.fixture
def repository() -> InMemoryDocumentRepository:
    return InMemoryDocumentRepository()


@pytest.fixture
def service(repository: InMemoryDocumentRepository) -> DocumentIngestionService:
    return DocumentIngestionService(
        repository=repository,
        embeddings=HashingEmbedder(dimensions=384),
        chunking=ChunkingConfig(max_tokens=60, overlap_tokens=10, min_tokens=0),
    )


def ingest(
    service: DocumentIngestionService,
    data: bytes,
    *,
    filename: str = "document.txt",
    content_type: str = TEXT_TYPE,
) -> uuid.UUID:
    document, _ = service.register(data, filename=filename, content_type=content_type)
    service.process(document.id, data, content_type=content_type)
    return document.id


class TestRegister:
    def test_a_new_upload_starts_as_pending(self, service: DocumentIngestionService) -> None:
        document, is_new = service.register(
            b"content", filename="notes.txt", content_type=TEXT_TYPE
        )

        assert is_new is True
        assert document.status is DocumentStatus.PENDING
        assert document.byte_size == len(b"content")

    def test_identical_bytes_return_the_existing_document(
        self, service: DocumentIngestionService
    ) -> None:
        first, _ = service.register(b"same", filename="a.txt", content_type=TEXT_TYPE)
        second, is_new = service.register(b"same", filename="b.txt", content_type=TEXT_TYPE)

        assert is_new is False
        assert second.id == first.id

    def test_different_bytes_are_separate_documents(
        self, service: DocumentIngestionService
    ) -> None:
        first, _ = service.register(b"one", filename="a.txt", content_type=TEXT_TYPE)
        second, is_new = service.register(b"two", filename="a.txt", content_type=TEXT_TYPE)

        assert is_new is True
        assert second.id != first.id


class TestProcess:
    def test_a_text_document_becomes_ready_with_embedded_chunks(
        self, service: DocumentIngestionService, repository: InMemoryDocumentRepository
    ) -> None:
        body = " ".join(f"Sentence {index} of the report." for index in range(40)).encode()

        document_id = ingest(service, body)

        document = repository.documents[document_id]
        assert document.status is DocumentStatus.READY
        assert document.chunk_count > 1
        assert len(repository.chunks[document_id]) == document.chunk_count
        assert all(len(item.embedding) == 384 for item in repository.chunks[document_id])

    def test_the_stored_text_still_resolves_every_chunk(
        self, service: DocumentIngestionService, repository: InMemoryDocumentRepository
    ) -> None:
        body = " ".join(f"Sentence {index} of the report." for index in range(40)).encode()

        document_id = ingest(service, body)

        text = repository.texts[document_id]
        for item in repository.chunks[document_id]:
            assert text[item.chunk.char_start : item.chunk.char_end] == item.chunk.text

    def test_a_pdf_records_its_page_count(
        self, service: DocumentIngestionService, repository: InMemoryDocumentRepository
    ) -> None:
        pdf = build_pdf(["First page of the report.", "Second page of the report."])

        document_id = ingest(service, pdf, filename="report.pdf", content_type=PDF_TYPE)

        assert repository.documents[document_id].page_count == 2

    def test_status_moves_through_processing_before_ready(
        self, service: DocumentIngestionService, repository: InMemoryDocumentRepository
    ) -> None:
        document_id = ingest(service, b"A short document with a sentence in it.")

        statuses = [
            status for recorded, status in repository.status_history if recorded == document_id
        ]
        assert statuses == [
            DocumentStatus.PENDING,
            DocumentStatus.PROCESSING,
            DocumentStatus.READY,
        ]

    def test_a_document_without_text_fails_with_a_reason(
        self, service: DocumentIngestionService, repository: InMemoryDocumentRepository
    ) -> None:
        # A scanned PDF reaches this point looking valid, and only the extractor can tell.
        document_id = ingest(service, build_pdf(["", ""]), content_type=PDF_TYPE)

        document = repository.documents[document_id]
        assert document.status is DocumentStatus.FAILED
        assert document.failure_reason is not None
        assert "OCR" in document.failure_reason

    def test_an_unsupported_format_fails_instead_of_raising(
        self, service: DocumentIngestionService, repository: InMemoryDocumentRepository
    ) -> None:
        # Background work has no request left to return an error to, so failures are recorded.
        document_id = ingest(service, b"payload", content_type="application/msword")

        assert repository.documents[document_id].status is DocumentStatus.FAILED

    def test_a_corrupt_pdf_fails_with_a_reason(
        self, service: DocumentIngestionService, repository: InMemoryDocumentRepository
    ) -> None:
        document_id = ingest(service, b"%PDF-1.4 broken", content_type=PDF_TYPE)

        document = repository.documents[document_id]
        assert document.status is DocumentStatus.FAILED
        assert document.failure_reason is not None

    def test_reprocessing_replaces_the_previous_chunks(
        self, service: DocumentIngestionService, repository: InMemoryDocumentRepository
    ) -> None:
        body = " ".join(f"Sentence {index} of the report." for index in range(40)).encode()
        document_id = ingest(service, body)
        first_count = len(repository.chunks[document_id])

        service.process(document_id, body, content_type=TEXT_TYPE)

        assert len(repository.chunks[document_id]) == first_count

    def test_a_document_longer_than_one_embedding_batch_is_fully_embedded(
        self, service: DocumentIngestionService, repository: InMemoryDocumentRepository
    ) -> None:
        body = " ".join(f"Sentence {index} describes a distinct fact." for index in range(400))

        document_id = ingest(service, body.encode())

        chunks = repository.chunks[document_id]
        assert len(chunks) > 32  # more than one batch
        assert [item.chunk.index for item in chunks] == list(range(len(chunks)))
