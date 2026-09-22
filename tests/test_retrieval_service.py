# Tests retrieval decisions: the relevance floor, top-k, and the three outcomes of a search.

from __future__ import annotations

import uuid

import pytest

from app.db.models import DocumentStatus
from app.embeddings.hashing import HashingEmbedder
from app.ingestion.service import StoredDocument
from app.retrieval.models import RetrievalStatus, ScoredChunk
from app.retrieval.service import (
    DocumentNotSearchableError,
    InvalidQueryError,
    RetrievalService,
    UnknownDocumentError,
)

DOCUMENT_ID = uuid.uuid4()


class StubDocuments:
    def __init__(self, document: StoredDocument | None) -> None:
        self.document = document

    def get(self, document_id: uuid.UUID) -> StoredDocument | None:
        return self.document


class StubSearch:
    """Returns fixed candidates, so the test controls the scores under examination."""

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.requested_limit: int | None = None

    def search(
        self, document_id: uuid.UUID, query_vector: list[float], limit: int
    ) -> list[ScoredChunk]:
        self.requested_limit = limit
        ranked = sorted(self.scores, reverse=True)[:limit]
        return [
            ScoredChunk(
                chunk_id=uuid.uuid4(),
                document_id=document_id,
                index=index,
                text=f"Passage number {index} of the document.",
                char_start=index * 100,
                char_end=index * 100 + 40,
                page_start=1,
                page_end=1,
                score=score,
            )
            for index, score in enumerate(ranked)
        ]


def ready_document() -> StoredDocument:
    return StoredDocument(
        id=DOCUMENT_ID,
        filename="report.pdf",
        content_type="application/pdf",
        byte_size=100,
        status=DocumentStatus.READY,
        chunk_count=3,
    )


MISSING = "missing"


def build_service(
    scores: list[float],
    *,
    document: StoredDocument | str | None = MISSING,
    top_k: int = 5,
    floor: float = 0.35,
) -> tuple[RetrievalService, StubSearch]:
    resolved = ready_document() if document == MISSING else document
    search = StubSearch(scores)
    service = RetrievalService(
        documents=StubDocuments(resolved),  # type: ignore[arg-type]
        chunks=search,
        embeddings=HashingEmbedder(dimensions=384),
        top_k=top_k,
        min_relevance_score=floor,
    )
    return service, search


class TestSearchOutcomes:
    def test_strong_matches_count_as_evidence(self) -> None:
        service, _ = build_service([0.82, 0.61, 0.12])

        result = service.search(DOCUMENT_ID, "yıllık izin kaç gün")

        assert result.status is RetrievalStatus.EVIDENCE_FOUND
        assert result.has_evidence is True
        assert [round(chunk.score, 2) for chunk in result.chunks] == [0.82, 0.61]

    def test_weak_matches_are_reported_as_low_relevance(self) -> None:
        # The document has content, but none of it bears on the question. Returning the
        # closest passage anyway is how a grounded system starts inventing answers.
        service, _ = build_service([0.21, 0.14, 0.03])

        result = service.search(DOCUMENT_ID, "roma imparatorluğu")

        assert result.status is RetrievalStatus.LOW_RELEVANCE
        assert result.chunks == []
        assert result.has_evidence is False

    def test_an_empty_index_is_reported_as_no_matches(self) -> None:
        service, _ = build_service([])

        result = service.search(DOCUMENT_ID, "herhangi bir soru")

        assert result.status is RetrievalStatus.NO_MATCHES
        assert result.best_score is None

    def test_a_score_exactly_on_the_floor_counts(self) -> None:
        service, _ = build_service([0.35], floor=0.35)

        assert service.search(DOCUMENT_ID, "soru").status is RetrievalStatus.EVIDENCE_FOUND


class TestRetrievalMetadata:
    def test_rejected_candidates_are_still_reported(self) -> None:
        # Without this, a low-relevance result is indistinguishable from a broken pipeline.
        service, _ = build_service([0.30, 0.22])

        result = service.search(DOCUMENT_ID, "soru")

        assert result.candidates_considered == 2
        assert result.best_score == pytest.approx(0.30)
        assert result.min_relevance_score == 0.35

    def test_the_configured_top_k_is_passed_to_the_search(self) -> None:
        service, search = build_service([0.9] * 10, top_k=3)

        result = service.search(DOCUMENT_ID, "soru")

        assert search.requested_limit == 3
        assert len(result.chunks) == 3


class TestQueryValidation:
    def test_whitespace_is_collapsed(self) -> None:
        service, _ = build_service([0.9])

        result = service.search(DOCUMENT_ID, "  yıllık   izin \n hakkı ")

        assert result.query == "yıllık izin hakkı"

    def test_a_blank_question_is_rejected(self) -> None:
        service, _ = build_service([0.9])

        with pytest.raises(InvalidQueryError):
            service.search(DOCUMENT_ID, "   \n  ")

    def test_an_overlong_question_is_rejected(self) -> None:
        service, _ = build_service([0.9])

        with pytest.raises(InvalidQueryError, match="longer than"):
            service.search(DOCUMENT_ID, "a " * 800)


class TestDocumentState:
    def test_an_unknown_document_is_refused(self) -> None:
        service, _ = build_service([0.9], document=None)

        with pytest.raises(UnknownDocumentError):
            service.search(DOCUMENT_ID, "soru")

    @pytest.mark.parametrize(
        "status",
        [DocumentStatus.PENDING, DocumentStatus.PROCESSING, DocumentStatus.FAILED],
    )
    def test_a_document_that_is_not_ready_is_refused(self, status: DocumentStatus) -> None:
        # Searching mid-ingestion would quietly return partial results.
        document = ready_document().model_copy(update={"status": status})
        service, _ = build_service([0.9], document=document)

        with pytest.raises(DocumentNotSearchableError):
            service.search(DOCUMENT_ID, "soru")

    def test_a_failed_document_reports_why(self) -> None:
        document = ready_document().model_copy(
            update={"status": DocumentStatus.FAILED, "failure_reason": "No text found."}
        )
        service, _ = build_service([0.9], document=document)

        with pytest.raises(DocumentNotSearchableError, match=r"No text found\."):
            service.search(DOCUMENT_ID, "soru")


class TestSourceReferences:
    def test_a_reference_points_at_the_stored_character_range(self) -> None:
        service, _ = build_service([0.9])

        reference = service.search(DOCUMENT_ID, "soru").references()[0]

        assert reference.document_id == DOCUMENT_ID
        assert reference.char_end > reference.char_start
        assert reference.page == 1
        assert reference.snippet

    def test_a_long_snippet_is_shortened(self) -> None:
        service, _ = build_service([0.9])
        chunk = service.search(DOCUMENT_ID, "soru").chunks[0]

        reference = chunk.model_copy(update={"text": "kelime " * 200}).as_reference()

        assert len(reference.snippet) <= 240
        assert reference.snippet.endswith("…")
