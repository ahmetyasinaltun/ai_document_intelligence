# HTTP endpoint for asking a question about a document and getting a grounded answer.

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi import status as http_status
from pydantic import BaseModel, Field

from app.api.dependencies import get_answer_service
from app.api.search import RetrievalMetadata
from app.generation.service import Answer, AnswerService, AnswerStatus
from app.retrieval.models import SourceReference
from app.retrieval.service import (
    DocumentNotSearchableError,
    EmptyQueryError,
    UnknownDocumentError,
)

router = APIRouter(prefix="/documents", tags=["answers"])


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class AskResponse(BaseModel):
    """The answer, the passages it rests on, and how it was produced.

    ``status`` is what a caller should branch on. An `insufficient_evidence` reply is a
    successful request with an honest answer, not an error.
    """

    question: str
    status: AnswerStatus
    answer: str
    sources: list[SourceReference]
    model: str | None
    note: str | None
    retrieval: RetrievalMetadata

    @classmethod
    def from_answer(cls, answer: Answer) -> AskResponse:
        return cls(
            question=answer.question,
            status=answer.status,
            answer=answer.text,
            sources=answer.sources,
            model=answer.model,
            note=answer.note,
            retrieval=RetrievalMetadata(
                top_k=answer.retrieval.top_k,
                min_relevance_score=answer.retrieval.min_relevance_score,
                candidates_considered=answer.retrieval.candidates_considered,
                best_score=answer.retrieval.best_score,
            ),
        )


@router.post(
    "/{document_id}/ask",
    response_model=AskResponse,
    summary="Ask a question and get an answer grounded in the document",
)
def ask_document(
    document_id: uuid.UUID,
    request: AskRequest,
    service: Annotated[AnswerService, Depends(get_answer_service)],
) -> AskResponse:
    """Answer a question using only the passages retrieved from this document.

    When the document does not support an answer, the reply says so and returns no sources.
    That is a normal result: a confident answer with no basis would be worse than none.
    """
    try:
        answer = service.answer(document_id, request.question)
    except UnknownDocumentError as error:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND, detail=str(error)
        ) from error
    except DocumentNotSearchableError as error:
        raise HTTPException(status_code=http_status.HTTP_409_CONFLICT, detail=str(error)) from error
    except EmptyQueryError as error:
        raise HTTPException(
            status_code=http_status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(error)
        ) from error

    if answer.status is AnswerStatus.GENERATION_FAILED:
        # Retrieval worked and the evidence was there; the model could not be reached. That is
        # a temporary upstream problem, so it is reported as one rather than as a bad answer.
        raise HTTPException(
            status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=answer.note or "The answer could not be generated.",
        )

    return AskResponse.from_answer(answer)
