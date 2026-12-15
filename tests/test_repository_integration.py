# Verifies the SQL repository against a real PostgreSQL with pgvector. Skipped without one.

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator

import pytest
from sqlalchemy import delete, inspect, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.chunking.chunker import TextChunk
from app.db.models import ChunkRecord, DocumentRecord, DocumentStatus
from app.db.repository import SqlChunkSearchRepository, SqlDocumentRepository
from app.db.session import get_session_factory
from app.embeddings.hashing import HashingEmbedder
from app.ingestion.service import EmbeddedChunk

pytestmark = pytest.mark.integration

EMBEDDER = HashingEmbedder(dimensions=384)


@pytest.fixture(scope="module")
def session_factory() -> Callable[[], Session]:
    """Connect to the configured database, or skip the whole module."""
    factory = get_session_factory()
    try:
        with factory() as session:
            session.execute(text("select 1"))
            tables = inspect(session.get_bind()).get_table_names()
    except OperationalError as error:
        pytest.skip(f"No database available: {error.__class__.__name__}")

    if "chunks" not in tables:
        pytest.skip("Schema not migrated. Run `uv run alembic upgrade head`.")

    return factory


@pytest.fixture
def repository(session_factory: Callable[[], Session]) -> SqlDocumentRepository:
    return SqlDocumentRepository(session_factory)


@pytest.fixture
def cleanup(session_factory: Callable[[], Session]) -> Iterator[list[uuid.UUID]]:
    created: list[uuid.UUID] = []
    yield created
    with session_factory() as session:
        for document_id in created:
            session.execute(delete(DocumentRecord).where(DocumentRecord.id == document_id))
        session.commit()


def make_chunks(texts: list[str]) -> list[EmbeddedChunk]:
    vectors = EMBEDDER.embed_passages(texts)
    offset = 0
    chunks: list[EmbeddedChunk] = []
    for index, (body, vector) in enumerate(zip(texts, vectors, strict=True)):
        chunks.append(
            EmbeddedChunk(
                chunk=TextChunk(
                    index=index,
                    text=body,
                    char_start=offset,
                    char_end=offset + len(body),
                    token_estimate=len(body.split()),
                    page_start=1,
                    page_end=1,
                ),
                embedding=vector,
            )
        )
        offset += len(body) + 1
    return chunks


def create_document(
    repository: SqlDocumentRepository,
    cleanup: list[uuid.UUID],
    *,
    suffix: str,
) -> uuid.UUID:
    document = repository.create(
        content_hash=f"hash-{suffix}-{uuid.uuid4().hex}",
        filename="report.pdf",
        content_type="application/pdf",
        byte_size=1024,
    )
    cleanup.append(document.id)
    return document.id


class TestSqlDocumentRepository:
    def test_a_created_document_is_found_by_its_content_hash(
        self, repository: SqlDocumentRepository, cleanup: list[uuid.UUID]
    ) -> None:
        content_hash = f"hash-{uuid.uuid4().hex}"
        document = repository.create(
            content_hash=content_hash,
            filename="report.pdf",
            content_type="application/pdf",
            byte_size=10,
        )
        cleanup.append(document.id)

        found = repository.find_by_content_hash(content_hash)

        assert found is not None
        assert found.id == document.id
        assert found.status is DocumentStatus.PENDING

    def test_an_unknown_hash_returns_nothing(self, repository: SqlDocumentRepository) -> None:
        assert repository.find_by_content_hash("absent") is None

    def test_storing_an_extraction_makes_the_document_ready(
        self, repository: SqlDocumentRepository, cleanup: list[uuid.UUID]
    ) -> None:
        document_id = create_document(repository, cleanup, suffix="ready")
        chunks = make_chunks(["First passage of text.", "Second passage of text."])

        repository.store_extraction(
            document_id,
            text="First passage of text. Second passage of text.",
            page_count=2,
            chunks=chunks,
        )

        stored = repository.get(document_id)
        assert stored is not None
        assert stored.status is DocumentStatus.READY
        assert stored.chunk_count == 2
        assert stored.page_count == 2
        assert repository.get_text(document_id) == "First passage of text. Second passage of text."

    def test_an_unknown_document_has_no_text(self, repository: SqlDocumentRepository) -> None:
        assert repository.get_text(uuid.uuid4()) is None

    def test_reprocessing_replaces_the_previous_chunks(
        self,
        repository: SqlDocumentRepository,
        cleanup: list[uuid.UUID],
        session_factory: Callable[[], Session],
    ) -> None:
        document_id = create_document(repository, cleanup, suffix="replace")
        repository.store_extraction(
            document_id,
            text="one two three",
            page_count=1,
            chunks=make_chunks(["one", "two", "three"]),
        )

        repository.store_extraction(
            document_id, text="only one", page_count=1, chunks=make_chunks(["only one"])
        )

        with session_factory() as session:
            remaining = session.scalars(
                select(ChunkRecord).where(ChunkRecord.document_id == document_id)
            ).all()
        assert len(remaining) == 1

    def test_a_failure_is_recorded_with_its_reason(
        self, repository: SqlDocumentRepository, cleanup: list[uuid.UUID]
    ) -> None:
        document_id = create_document(repository, cleanup, suffix="failed")

        repository.mark_failed(document_id, "No machine-readable text found.")

        stored = repository.get(document_id)
        assert stored is not None
        assert stored.status is DocumentStatus.FAILED
        assert stored.failure_reason == "No machine-readable text found."

    def test_deleting_a_document_removes_its_chunks(
        self,
        repository: SqlDocumentRepository,
        cleanup: list[uuid.UUID],
        session_factory: Callable[[], Session],
    ) -> None:
        document_id = create_document(repository, cleanup, suffix="cascade")
        repository.store_extraction(
            document_id, text="one two", page_count=1, chunks=make_chunks(["one", "two"])
        )

        with session_factory() as session:
            session.execute(delete(DocumentRecord).where(DocumentRecord.id == document_id))
            session.commit()
            remaining = session.scalars(
                select(ChunkRecord).where(ChunkRecord.document_id == document_id)
            ).all()

        assert remaining == []


class TestVectorSearch:
    def test_cosine_distance_ranks_the_matching_passage_first(
        self,
        repository: SqlDocumentRepository,
        cleanup: list[uuid.UUID],
        session_factory: Callable[[], Session],
    ) -> None:
        # Proves the vector column and the distance operator work, independently of the
        # retrieval module that will use them.
        document_id = create_document(repository, cleanup, suffix="search")
        repository.store_extraction(
            document_id,
            text="irrelevant",
            page_count=1,
            chunks=make_chunks(
                [
                    "The annual revenue of the company grew last year.",
                    "Cats sleep for most of the day.",
                ]
            ),
        )
        query = EMBEDDER.embed_query("annual revenue of the company")

        with session_factory() as session:
            best = session.scalars(
                select(ChunkRecord)
                .where(ChunkRecord.document_id == document_id)
                .order_by(ChunkRecord.embedding.cosine_distance(query))
                .limit(1)
            ).first()

        assert best is not None
        assert "revenue" in best.text


class TestSqlChunkSearchRepository:
    def test_the_closest_chunk_comes_first_with_a_similarity_score(
        self,
        repository: SqlDocumentRepository,
        cleanup: list[uuid.UUID],
        session_factory: Callable[[], Session],
    ) -> None:
        document_id = create_document(repository, cleanup, suffix="vector-search")
        repository.store_extraction(
            document_id,
            text="irrelevant",
            page_count=1,
            chunks=make_chunks(
                [
                    "The annual revenue of the company grew last year.",
                    "Cats sleep for most of the day.",
                ]
            ),
        )
        search = SqlChunkSearchRepository(session_factory)

        results = search.search(
            document_id, EMBEDDER.embed_query("annual revenue of the company"), limit=2
        )

        assert len(results) == 2
        assert "revenue" in results[0].text
        assert results[0].score > results[1].score
        assert 0.0 <= results[0].score <= 1.0

    def test_the_limit_is_respected(
        self,
        repository: SqlDocumentRepository,
        cleanup: list[uuid.UUID],
        session_factory: Callable[[], Session],
    ) -> None:
        document_id = create_document(repository, cleanup, suffix="vector-limit")
        repository.store_extraction(
            document_id,
            text="irrelevant",
            page_count=1,
            chunks=make_chunks([f"Passage number {index}." for index in range(5)]),
        )
        search = SqlChunkSearchRepository(session_factory)

        results = search.search(document_id, EMBEDDER.embed_query("passage"), limit=2)

        assert len(results) == 2

    def test_search_is_scoped_to_one_document(
        self,
        repository: SqlDocumentRepository,
        cleanup: list[uuid.UUID],
        session_factory: Callable[[], Session],
    ) -> None:
        # One document must never answer with another document's passages.
        mine = create_document(repository, cleanup, suffix="vector-mine")
        other = create_document(repository, cleanup, suffix="vector-other")
        repository.store_extraction(
            mine, text="x", page_count=1, chunks=make_chunks(["The annual revenue grew."])
        )
        repository.store_extraction(
            other, text="y", page_count=1, chunks=make_chunks(["The annual revenue grew."])
        )
        search = SqlChunkSearchRepository(session_factory)

        results = search.search(mine, EMBEDDER.embed_query("annual revenue"), limit=10)

        assert len(results) == 1
        assert results[0].document_id == mine
