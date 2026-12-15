# Builds the objects request handlers need, so routes never construct their own dependencies.

from __future__ import annotations

from fastapi import HTTPException
from fastapi import status as http_status

from app.chunking.chunker import ChunkingConfig
from app.config import Settings, get_settings
from app.db.repository import SqlChunkSearchRepository, SqlDocumentRepository
from app.db.session import get_session_factory
from app.embeddings.factory import build_embedding_provider
from app.generation.base import GenerationError
from app.generation.factory import build_generation_provider
from app.generation.service import AnswerService
from app.ingestion.service import DocumentIngestionService
from app.retrieval.service import RetrievalService


def get_app_settings() -> Settings:
    return get_settings()


def get_ingestion_service() -> DocumentIngestionService:
    """Assemble the ingestion pipeline from configuration.

    Tests replace this with FastAPI dependency overrides, which is why the wiring lives in one
    function instead of being spread across the route handlers.
    """
    settings = get_settings()
    return DocumentIngestionService(
        repository=SqlDocumentRepository(get_session_factory(settings)),
        embeddings=build_embedding_provider(settings),
        chunking=ChunkingConfig.from_settings(settings),
    )


def get_retrieval_service() -> RetrievalService:
    """Assemble the retrieval pipeline from configuration."""
    settings = get_settings()
    session_factory = get_session_factory(settings)
    return RetrievalService(
        documents=SqlDocumentRepository(session_factory),
        chunks=SqlChunkSearchRepository(session_factory),
        embeddings=build_embedding_provider(settings),
        top_k=settings.retrieval_top_k,
        min_relevance_score=settings.min_relevance_score,
    )


def get_answer_service() -> AnswerService:
    """Assemble retrieval and generation into the answering pipeline.

    A missing provider key is a deployment problem, not a crash: the caller is told the
    answering service is unavailable and why, while upload and search keep working.
    """
    settings = get_settings()
    try:
        generator = build_generation_provider(settings)
    except GenerationError as error:
        raise HTTPException(
            status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error

    return AnswerService(
        retrieval=get_retrieval_service(),
        generator=generator,
        max_output_tokens=settings.generation_max_output_tokens,
    )
