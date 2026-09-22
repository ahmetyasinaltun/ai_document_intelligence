# HTTP endpoint for searching one document, including the metadata that makes retrieval inspectable.

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi import status as http_status
from pydantic import BaseModel, Field

from app.api.dependencies import get_retrieval_service
from app.api.schemas import RetrievalMetadata
from app.retrieval.models import RetrievalResult, RetrievalStatus, SourceReference
from app.retrieval.service import (
    DocumentNotSearchableError,
    InvalidQueryError,
    RetrievalService,
    UnknownDocumentError,
)

router = APIRouter(prefix="/documents", tags=["retrieval"])


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)


class SearchResponse(BaseModel):
    query: str
    status: RetrievalStatus
    sources: list[SourceReference]
    retrieval: RetrievalMetadata

    @classmethod
    def from_result(cls, result: RetrievalResult) -> SearchResponse:
        return cls(
            query=result.query,
            status=result.status,
            sources=result.references(),
            retrieval=RetrievalMetadata.from_result(result),
        )


@router.post(
    "/{document_id}/search",
    response_model=SearchResponse,
    summary="Find the passages of a document that bear on a question",
)
def search_document(
    document_id: uuid.UUID,
    request: SearchRequest,
    service: Annotated[RetrievalService, Depends(get_retrieval_service)],
) -> SearchResponse:
    """Search one document and report what was found, including what fell short.

    A question the document does not cover is answered with `low_relevance` and an empty
    source list, not with the closest passage available. Passing weak matches off as evidence
    is how a grounded system starts making things up.
    """
    try:
        result = service.search(document_id, request.query)
    except UnknownDocumentError as error:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND, detail=str(error)
        ) from error
    except DocumentNotSearchableError as error:
        raise HTTPException(status_code=http_status.HTTP_409_CONFLICT, detail=str(error)) from error
    except InvalidQueryError as error:
        raise HTTPException(
            status_code=http_status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(error)
        ) from error

    return SearchResponse.from_result(result)
