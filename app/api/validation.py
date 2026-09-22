# Validates uploads before any parsing happens: size, declared type and a safe display name.

from __future__ import annotations

import re
from pathlib import PurePosixPath

from fastapi import HTTPException, UploadFile, status

from app.config import Settings

READ_CHUNK_SIZE = 64 * 1024
_UNSAFE_CHARACTERS = re.compile(r"[^\w.\- ]", re.UNICODE)
FALLBACK_FILENAME = "document"


async def read_upload(upload: UploadFile, settings: Settings) -> bytes:
    """Read an upload, refusing anything larger than the configured limit.

    The file is read in pieces and the limit is checked as it grows, so an oversized upload is
    rejected without ever being held in memory in full.
    """
    declared_type = (upload.content_type or "").split(";", 1)[0].strip().lower()
    if declared_type not in settings.allowed_content_types:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported content type {declared_type or 'unknown'!r}. "
                f"Supported types: {', '.join(settings.allowed_content_types)}."
            ),
        )

    buffer = bytearray()
    while piece := await upload.read(READ_CHUNK_SIZE):
        buffer.extend(piece)
        if len(buffer) > settings.max_upload_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"The file exceeds the {settings.max_upload_bytes} byte limit.",
            )

    if not buffer:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty.",
        )

    return bytes(buffer)


def safe_filename(raw: str | None) -> str:
    """Reduce an uploaded filename to something safe to store and display.

    Nothing is ever written to disk under this name, so this protects the reader and the logs
    rather than the filesystem: directory components are dropped and control characters are
    removed so a crafted name cannot forge a path or break a log line.
    """
    candidate = PurePosixPath((raw or "").replace("\\", "/")).name
    candidate = _UNSAFE_CHARACTERS.sub("_", candidate).strip(" .")
    return candidate[:255] or FALLBACK_FILENAME
