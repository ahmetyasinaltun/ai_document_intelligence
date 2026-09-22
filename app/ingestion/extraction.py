# Extracts text from supported uploads and normalizes it into a single citable representation.

from __future__ import annotations

import re
import unicodedata
from enum import StrEnum
from io import BytesIO
from pathlib import PurePosixPath

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.ingestion.documents import ExtractedDocument, PageSpan
from app.ingestion.errors import (
    CorruptDocumentError,
    NoExtractableTextError,
    UnsupportedFormatError,
)

PAGE_SEPARATOR = "\n\n"

# Tried in order. Turkish documents produced on Windows are commonly cp1254, which is why
# it is attempted before the lossy fallback.
TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "cp1254", "latin-1")

_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_UNICODE_SPACES = re.compile(r"[\u00a0\u2000-\u200a\u202f\u205f\u3000]")
_TRAILING_SPACES = re.compile(r"[ \t]+$", re.MULTILINE)
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")


class DocumentFormat(StrEnum):
    PDF = "pdf"
    PLAIN_TEXT = "plain_text"


_CONTENT_TYPE_FORMATS = {
    "application/pdf": DocumentFormat.PDF,
    "text/plain": DocumentFormat.PLAIN_TEXT,
    "text/markdown": DocumentFormat.PLAIN_TEXT,
}

_EXTENSION_FORMATS = {
    ".pdf": DocumentFormat.PDF,
    ".txt": DocumentFormat.PLAIN_TEXT,
    ".md": DocumentFormat.PLAIN_TEXT,
}


def resolve_format(content_type: str | None, filename: str | None) -> DocumentFormat:
    """Decide how to parse an upload, preferring the declared content type.

    The filename is only a hint and is never used as a filesystem path, so a hostile name
    such as ``../../etc/passwd.pdf`` can at most select the PDF parser.
    """
    if content_type:
        declared = content_type.split(";", 1)[0].strip().lower()
        if declared in _CONTENT_TYPE_FORMATS:
            return _CONTENT_TYPE_FORMATS[declared]

    if filename:
        suffix = PurePosixPath(filename.replace("\\", "/")).suffix.lower()
        if suffix in _EXTENSION_FORMATS:
            return _EXTENSION_FORMATS[suffix]

    raise UnsupportedFormatError(
        f"Unsupported document: content_type={content_type!r}, filename={filename!r}. "
        "Supported formats are PDF and plain text."
    )


def normalize_text(raw: str) -> str:
    """Make extracted text stable enough that character offsets stay meaningful.

    Normalization happens once, before chunking, so every stored offset refers to the same
    string. Re-normalizing later would silently invalidate existing citations.
    """
    text = unicodedata.normalize("NFC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _UNICODE_SPACES.sub(" ", text)
    text = text.replace("\t", " ")
    text = _CONTROL_CHARACTERS.sub("", text)
    text = _TRAILING_SPACES.sub("", text)
    text = _EXCESS_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def decode_text_bytes(data: bytes) -> str:
    """Decode a plain-text upload, trying the encodings a Turkish or English file may use."""
    for encoding in TEXT_ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    # latin-1 never fails, so this is defensive only.
    return data.decode("utf-8", errors="replace")


def extract_document(
    data: bytes,
    *,
    content_type: str | None = None,
    filename: str | None = None,
) -> ExtractedDocument:
    """Extract and normalize an upload into the representation the rest of the pipeline uses."""
    document_format = resolve_format(content_type, filename)

    if document_format is DocumentFormat.PDF:
        document = _extract_pdf(data)
    else:
        document = _extract_plain_text(data)

    if document.is_empty:
        raise NoExtractableTextError(
            "No machine-readable text found. Scanned or image-only documents are not "
            "supported because OCR is out of scope."
        )
    return document


def _extract_plain_text(data: bytes) -> ExtractedDocument:
    return ExtractedDocument(text=normalize_text(decode_text_bytes(data)), pages=())


def _extract_pdf(data: bytes) -> ExtractedDocument:
    try:
        reader = PdfReader(BytesIO(data))
        # An empty user password is common for read-protected files; anything else is
        # treated as unreadable rather than guessed at.
        if reader.is_encrypted and reader.decrypt("") == 0:
            raise CorruptDocumentError("The PDF is password protected and cannot be read.")
        raw_pages = [page.extract_text() or "" for page in reader.pages]
    except CorruptDocumentError:
        raise
    except (PdfReadError, OSError, ValueError) as error:
        raise CorruptDocumentError(f"The PDF could not be parsed: {error}") from error

    segments: list[str] = []
    spans: list[PageSpan] = []
    cursor = 0

    for page_number, raw_page in enumerate(raw_pages, start=1):
        page_text = normalize_text(raw_page)
        if segments and page_text:
            cursor += len(PAGE_SEPARATOR)
            segments.append(PAGE_SEPARATOR)
        # Pages without text still get a span so page numbers keep matching the source file.
        spans.append(
            PageSpan(page_number=page_number, char_start=cursor, char_end=cursor + len(page_text))
        )
        if page_text:
            segments.append(page_text)
            cursor += len(page_text)

    return ExtractedDocument(text="".join(segments), pages=tuple(spans))
