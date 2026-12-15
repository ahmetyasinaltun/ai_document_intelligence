# Tests the ask endpoint end to end over an ingested document, with no network and no API key.

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import (
    get_answer_service,
    get_app_settings,
    get_ingestion_service,
    get_retrieval_service,
)
from app.chunking.chunker import ChunkingConfig
from app.config import Settings
from app.embeddings.hashing import HashingEmbedder
from app.generation.base import RetryableModelError
from app.generation.fake import FakeGenerator
from app.generation.fallback import FallbackGenerator
from app.generation.service import AnswerService
from app.ingestion.service import DocumentIngestionService
from app.main import create_app
from app.retrieval.service import RetrievalService
from tests.fakes import InMemoryChunkSearch, InMemoryDocumentRepository, ScriptedGenerator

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
def generator() -> FakeGenerator:
    return FakeGenerator()


@pytest.fixture
def client(
    repository: InMemoryDocumentRepository, generator: FakeGenerator
) -> Iterator[TestClient]:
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
    answers = AnswerService(retrieval=retrieval, generator=generator)

    app = create_app(settings)
    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_ingestion_service] = lambda: ingestion
    app.dependency_overrides[get_retrieval_service] = lambda: retrieval
    app.dependency_overrides[get_answer_service] = lambda: answers

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def document_id(client: TestClient) -> str:
    response = client.post("/documents", files={"file": ("el-kitabi.txt", DOCUMENT, "text/plain")})
    assert client.get(f"/documents/{response.json()['id']}").json()["status"] == "ready"
    return str(response.json()["id"])


def ask(client: TestClient, document_id: str, question: str) -> object:
    return client.post(f"/documents/{document_id}/ask", json={"question": question})


class TestAsk:
    def test_a_supported_question_is_answered_with_sources(
        self, client: TestClient, document_id: str
    ) -> None:
        response = ask(client, document_id, "fazla mesai ücreti")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "answered"
        assert body["answer"]
        assert body["sources"]
        assert body["model"] == "fake"

    def test_every_source_points_into_the_document(
        self, client: TestClient, document_id: str
    ) -> None:
        body = ask(client, document_id, "fazla mesai ücreti").json()

        for source in body["sources"]:
            assert source["document_id"] == document_id
            assert source["char_end"] > source["char_start"]
            assert source["snippet"]

    def test_retrieval_metadata_accompanies_the_answer(
        self, client: TestClient, document_id: str
    ) -> None:
        body = ask(client, document_id, "fazla mesai ücreti").json()

        assert body["retrieval"]["candidates_considered"] > 0
        assert body["retrieval"]["min_relevance_score"] == 0.2

    def test_an_uncovered_question_is_refused_rather_than_answered(
        self, client: TestClient, document_id: str
    ) -> None:
        response = ask(client, document_id, "kuantum fiziği kara delik teleskop")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "insufficient_evidence"
        assert body["sources"] == []


class TestAskFailures:
    def test_an_unknown_document_is_a_not_found(self, client: TestClient) -> None:
        assert ask(client, str(uuid.uuid4()), "soru").status_code == 404

    def test_a_document_that_failed_ingestion_is_a_conflict(self, client: TestClient) -> None:
        response = client.post(
            "/documents", files={"file": ("scan.pdf", b"%PDF-1.4 broken", "application/pdf")}
        )

        assert ask(client, response.json()["id"], "soru").status_code == 409

    def test_a_blank_question_is_rejected(self, client: TestClient, document_id: str) -> None:
        assert ask(client, document_id, "   ").status_code == 422

    def test_an_unreachable_model_is_a_service_unavailable(
        self, repository: InMemoryDocumentRepository, document_id: str, client: TestClient
    ) -> None:
        # Retrieval worked and the evidence was there; only the model was unreachable. That is
        # an upstream outage, not a bad answer, and it must not be dressed up as one.
        exhausted = FallbackGenerator(
            [ScriptedGenerator("a", [RetryableModelError("503 UNAVAILABLE")])]
        )
        retrieval = RetrievalService(
            documents=repository,
            chunks=InMemoryChunkSearch(repository),
            embeddings=EMBEDDER,
            min_relevance_score=0.2,
        )
        client.app.dependency_overrides[get_answer_service] = lambda: AnswerService(
            retrieval=retrieval, generator=exhausted
        )

        response = ask(client, document_id, "fazla mesai ücreti")

        assert response.status_code == 503
        assert "503 UNAVAILABLE" in response.json()["detail"]

    def test_a_missing_provider_key_is_a_service_unavailable_with_its_reason(
        self, client: TestClient, document_id: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A fresh clone without a key must say what is missing, not answer with a bare 500.
        # Upload and search do not need the key, so only answering is unavailable.
        without_key = Settings(
            environment="test", generation_provider="gemini", gemini_api_key=None
        )
        monkeypatch.setattr("app.api.dependencies.get_settings", lambda: without_key)
        client.app.dependency_overrides.pop(get_answer_service)

        response = ask(client, document_id, "fazla mesai ücreti")

        assert response.status_code == 503
        assert "APP_GEMINI_API_KEY" in response.json()["detail"]
