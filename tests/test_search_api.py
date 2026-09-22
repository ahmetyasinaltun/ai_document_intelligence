# Tests the search endpoint against a fully ingested document, with no database and no network.

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import (
    get_app_settings,
    get_ingestion_service,
    get_retrieval_service,
)
from app.chunking.chunker import ChunkingConfig
from app.config import Settings
from app.embeddings.hashing import HashingEmbedder
from app.ingestion.service import DocumentIngestionService
from app.main import create_app
from app.retrieval.service import RetrievalService
from tests.fakes import InMemoryChunkSearch, InMemoryDocumentRepository

DOCUMENT = """Yıllık İzin
Çalışanların yıllık ücretli izin hakkı kıdemlerine göre belirlenir ve en az on dört gündür.

Fazla Mesai
Fazla mesai ücreti normal saat ücretinin yüzde elli fazlasıyla ödenir.

Masraf İadesi
Seyahat masrafları belge sunulduktan sonra otuz gün içinde iade edilir.
""".encode()

EMBEDDER = HashingEmbedder(dimensions=384)


@pytest.fixture
def repository() -> InMemoryDocumentRepository:
    return InMemoryDocumentRepository()


@pytest.fixture
def client(repository: InMemoryDocumentRepository) -> Iterator[TestClient]:
    settings = Settings(environment="test", embedding_provider="fake", min_relevance_score=0.2)
    ingestion = DocumentIngestionService(
        repository=repository,
        embeddings=EMBEDDER,
        chunking=ChunkingConfig(max_tokens=40, overlap_tokens=8, min_tokens=0),
    )
    retrieval = RetrievalService(
        documents=repository,
        chunks=InMemoryChunkSearch(repository),
        embeddings=EMBEDDER,
        top_k=settings.retrieval_top_k,
        min_relevance_score=settings.min_relevance_score,
    )

    app = create_app(settings)
    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_ingestion_service] = lambda: ingestion
    app.dependency_overrides[get_retrieval_service] = lambda: retrieval

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def document_id(client: TestClient) -> str:
    response = client.post("/documents", files={"file": ("el-kitabi.txt", DOCUMENT, "text/plain")})
    assert client.get(f"/documents/{response.json()['id']}").json()["status"] == "ready"
    return str(response.json()["id"])


def search(client: TestClient, document_id: str, query: str) -> object:
    return client.post(f"/documents/{document_id}/search", json={"query": query})


class TestSearch:
    def test_a_covered_question_returns_sources(self, client: TestClient, document_id: str) -> None:
        response = search(client, document_id, "fazla mesai ücreti")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "evidence_found"
        assert body["sources"]
        assert "mesai" in body["sources"][0]["snippet"].lower()

    def test_a_source_carries_the_full_citation_shape(
        self, client: TestClient, document_id: str
    ) -> None:
        body = search(client, document_id, "fazla mesai ücreti").json()

        source = body["sources"][0]
        assert set(source) == {
            "document_id",
            "chunk_id",
            "page",
            "char_start",
            "char_end",
            "score",
            "snippet",
        }
        assert source["document_id"] == document_id
        assert source["char_end"] > source["char_start"]

    def test_an_uncovered_question_returns_no_sources(
        self, client: TestClient, document_id: str
    ) -> None:
        response = search(client, document_id, "kuantum fiziği kara delik teleskop")

        body = response.json()
        assert body["status"] == "low_relevance"
        assert body["sources"] == []

    def test_retrieval_metadata_is_returned_even_when_nothing_qualifies(
        self, client: TestClient, document_id: str
    ) -> None:
        # A weak result has to be distinguishable from a broken pipeline.
        body = search(client, document_id, "kuantum fiziği kara delik teleskop").json()

        assert body["retrieval"]["candidates_considered"] > 0
        assert body["retrieval"]["min_relevance_score"] == 0.2
        assert body["retrieval"]["top_k"] == 5

    def test_the_query_is_echoed_after_normalization(
        self, client: TestClient, document_id: str
    ) -> None:
        body = search(client, document_id, "  fazla   mesai  ").json()

        assert body["query"] == "fazla mesai"


class TestSearchFailures:
    def test_an_unknown_document_is_a_not_found(self, client: TestClient) -> None:
        response = search(client, str(uuid.uuid4()), "soru")

        assert response.status_code == 404

    def test_a_document_that_failed_ingestion_is_a_conflict(
        self, client: TestClient, repository: InMemoryDocumentRepository
    ) -> None:
        response = client.post(
            "/documents", files={"file": ("scan.pdf", b"%PDF-1.4 broken", "application/pdf")}
        )
        failed_id = response.json()["id"]

        conflict = search(client, failed_id, "soru")

        assert conflict.status_code == 409

    def test_a_blank_question_is_rejected(self, client: TestClient, document_id: str) -> None:
        assert search(client, document_id, "   ").status_code == 422

    def test_a_missing_query_field_is_rejected(self, client: TestClient, document_id: str) -> None:
        response = client.post(f"/documents/{document_id}/search", json={})

        assert response.status_code == 422
