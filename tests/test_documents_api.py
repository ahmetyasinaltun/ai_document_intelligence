# Tests the upload endpoint: validation, deduplication, background ingestion and status.

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_app_settings, get_ingestion_service
from app.chunking.chunker import ChunkingConfig
from app.config import Settings
from app.embeddings.hashing import HashingEmbedder
from app.ingestion.service import DocumentIngestionService
from app.main import create_app
from tests.fakes import InMemoryDocumentRepository
from tests.fixtures.pdf_builder import build_pdf

MAX_UPLOAD_BYTES = 4096
BODY = " ".join(f"Sentence {index} of the report." for index in range(30)).encode()


@pytest.fixture
def repository() -> InMemoryDocumentRepository:
    return InMemoryDocumentRepository()


@pytest.fixture
def client(repository: InMemoryDocumentRepository) -> Iterator[TestClient]:
    settings = Settings(
        environment="test",
        embedding_provider="fake",
        max_upload_bytes=MAX_UPLOAD_BYTES,
    )
    service = DocumentIngestionService(
        repository=repository,
        embeddings=HashingEmbedder(dimensions=384),
        chunking=ChunkingConfig(max_tokens=60, overlap_tokens=10, min_tokens=0),
    )

    app = create_app(settings)
    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_ingestion_service] = lambda: service

    with TestClient(app) as test_client:
        yield test_client


def upload(
    client: TestClient,
    data: bytes,
    *,
    filename: str = "report.txt",
    content_type: str = "text/plain",
) -> object:
    return client.post("/documents", files={"file": (filename, data, content_type)})


class TestUploadValidation:
    def test_rejects_an_unsupported_content_type(self, client: TestClient) -> None:
        response = upload(client, b"data", filename="a.docx", content_type="application/msword")

        assert response.status_code == 415

    def test_rejects_a_file_over_the_size_limit(self, client: TestClient) -> None:
        response = upload(client, b"x" * (MAX_UPLOAD_BYTES + 1))

        assert response.status_code == 413

    def test_rejects_an_empty_file(self, client: TestClient) -> None:
        assert upload(client, b"").status_code == 400

    def test_stores_a_filename_without_path_components(
        self, client: TestClient, repository: InMemoryDocumentRepository
    ) -> None:
        response = upload(client, BODY, filename="../../etc/passwd.txt")

        stored = repository.documents[uuid.UUID(response.json()["id"])]
        assert stored.filename == "passwd.txt"


class TestUpload:
    def test_accepts_a_document_and_ingests_it(self, client: TestClient) -> None:
        response = upload(client, BODY)

        assert response.status_code == 202
        body = response.json()
        # The test client runs background tasks before returning, so ingestion is already done.
        assert client.get(f"/documents/{body['id']}").json()["status"] == "ready"

    def test_an_ingested_document_reports_its_chunks(self, client: TestClient) -> None:
        document_id = upload(client, BODY).json()["id"]

        body = client.get(f"/documents/{document_id}").json()

        assert body["chunk_count"] > 0
        assert body["failure_reason"] is None

    def test_the_same_file_uploaded_twice_is_not_ingested_again(
        self, client: TestClient, repository: InMemoryDocumentRepository
    ) -> None:
        first = upload(client, BODY)
        second = upload(client, BODY)

        assert first.status_code == 202
        assert second.status_code == 200
        assert second.json()["id"] == first.json()["id"]
        assert len(repository.documents) == 1

    def test_a_pdf_reports_its_page_count(self, client: TestClient) -> None:
        pdf = build_pdf(["First page of the report.", "Second page of the report."])

        response = upload(client, pdf, filename="report.pdf", content_type="application/pdf")

        body = client.get(f"/documents/{response.json()['id']}").json()
        assert body["page_count"] == 2

    def test_a_document_with_no_text_is_reported_as_failed(self, client: TestClient) -> None:
        pdf = build_pdf(["", ""])

        response = upload(client, pdf, filename="scan.pdf", content_type="application/pdf")

        body = client.get(f"/documents/{response.json()['id']}").json()
        assert body["status"] == "failed"
        assert "OCR" in body["failure_reason"]


class TestGetDocument:
    def test_an_unknown_document_is_a_not_found(self, client: TestClient) -> None:
        response = client.get("/documents/0f14d0ab-9605-4a62-a9e4-5ed26688389b")

        assert response.status_code == 404

    def test_a_malformed_id_is_rejected(self, client: TestClient) -> None:
        assert client.get("/documents/not-a-uuid").status_code == 422


class TestGetDocumentText:
    def test_returns_the_text_that_chunk_offsets_point_into(self, client: TestClient) -> None:
        document_id = upload(client, BODY).json()["id"]

        body = client.get(f"/documents/{document_id}/text").json()

        assert body["id"] == document_id
        assert body["filename"] == "report.txt"
        assert body["text"].startswith("Sentence 0 of the report.")

    def test_an_unknown_document_is_a_not_found(self, client: TestClient) -> None:
        assert client.get(f"/documents/{uuid.uuid4()}/text").status_code == 404

    def test_a_document_that_failed_ingestion_is_a_conflict(self, client: TestClient) -> None:
        document_id = upload(
            client, build_pdf(["", ""]), filename="scan.pdf", content_type="application/pdf"
        ).json()["id"]

        response = client.get(f"/documents/{document_id}/text")

        assert response.status_code == 409
        assert "failed" in response.json()["detail"]
