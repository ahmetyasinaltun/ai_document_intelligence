# Failure cases of document ingestion, kept explicit so the API can map them to responses.


class IngestionError(Exception):
    """Base class for every ingestion failure."""


class UnsupportedFormatError(IngestionError):
    """The uploaded file is not one of the supported formats."""


class CorruptDocumentError(IngestionError):
    """The file claims a supported format but cannot be parsed."""


class NoExtractableTextError(IngestionError):
    """The document parsed successfully but contains no machine-readable text.

    Typically a scanned or image-only PDF. OCR is out of scope, so this is reported
    to the user instead of being stored as an empty document.
    """
