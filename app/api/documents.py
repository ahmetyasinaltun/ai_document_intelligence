# HTTP endpoints for uploading documents and checking how their ingestion went.

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Response, UploadFile
from fastapi import status as http_status
from pydantic import BaseModel

from app.api.dependencies import get_app_settings, get_ingestion_service
from app.api.validation import read_upload, safe_filename
from app.config import Settings
from app.db.models import DocumentStatus
from app.ingestion.service import DocumentIngestionService, StoredDocument

router = APIRouter(prefix="/documents", tags=["documents"])


class DocumentResponse(BaseModel):
    """What the client needs to track a document through background ingestion."""

    id: uuid.UUID
    filename: str
    status: DocumentStatus
    page_count: int | None
    chunk_count: int
    failure_reason: str | None

    @classmethod
    def from_document(cls, document: StoredDocument) -> DocumentResponse:
        return cls(
            id=document.id,
            filename=document.filename,
            status=document.status,
            page_count=document.page_count,
            chunk_count=document.chunk_count,
            failure_reason=document.failure_reason,
        )


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=http_status.HTTP_202_ACCEPTED,
    summary="Upload a document for ingestion",
)
async def upload_document(
    response: Response,
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File()],
    settings: Annotated[Settings, Depends(get_app_settings)],
    service: Annotated[DocumentIngestionService, Depends(get_ingestion_service)],
) -> DocumentResponse:
    """Accept a document and ingest it in the background.

    Parsing and embedding a long PDF takes seconds, so the request returns as soon as the
    upload is recorded. The client polls the document until its status leaves ``processing``.

    Uploading the same bytes twice returns the existing document with ``200`` instead of
    ingesting it again.
    """
    data = await read_upload(file, settings)
    document, is_new = service.register(
        data,
        filename=safe_filename(file.filename),
        content_type=(file.content_type or "").split(";", 1)[0].strip().lower(),
    )

    if not is_new:
        response.status_code = http_status.HTTP_200_OK
        return DocumentResponse.from_document(document)

    background_tasks.add_task(
        service.process,
        document.id,
        data,
        content_type=document.content_type,
    )
    return DocumentResponse.from_document(document)


class DocumentTextResponse(BaseModel):
    """The stored text that citations point into.

    ``text[char_start:char_end]`` reproduces any source reference exactly, so a client can
    show each citation in place instead of trusting the snippet alone.
    """

    id: uuid.UUID
    filename: str
    text: str


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Check ingestion status",
)
def get_document(
    document_id: uuid.UUID,
    service: Annotated[DocumentIngestionService, Depends(get_ingestion_service)],
) -> DocumentResponse:
    return DocumentResponse.from_document(_require_document(service, document_id))


@router.get(
    "/{document_id}/text",
    response_model=DocumentTextResponse,
    summary="Read the extracted text that source references point into",
)
def get_document_text(
    document_id: uuid.UUID,
    service: Annotated[DocumentIngestionService, Depends(get_ingestion_service)],
) -> DocumentTextResponse:
    """Return the normalized text of a ready document.

    Until ingestion finishes there is no text whose offsets are final, so a document that is
    still processing, or that failed, is a conflict rather than an empty string.
    """
    document = _require_document(service, document_id)
    text = service.repository.get_text(document_id)
    if document.status is not DocumentStatus.READY or text is None:
        raise HTTPException(
            status_code=http_status.HTTP_409_CONFLICT,
            detail=f"Document {document_id} is {document.status.value}, not ready.",
        )
    return DocumentTextResponse(id=document.id, filename=document.filename, text=text)


def _require_document(service: DocumentIngestionService, document_id: uuid.UUID) -> StoredDocument:
    document = service.repository.get(document_id)
    if document is None:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"No document with id {document_id}.",
        )
    return document
