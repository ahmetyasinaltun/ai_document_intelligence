# Tests text extraction for both supported formats, including the documented failure cases.

from __future__ import annotations

import pytest

from app.ingestion.errors import (
    CorruptDocumentError,
    NoExtractableTextError,
    UnsupportedFormatError,
)
from app.ingestion.extraction import (
    DocumentFormat,
    extract_document,
    normalize_text,
    resolve_format,
)
from tests.fixtures.pdf_builder import build_pdf


class TestResolveFormat:
    def test_prefers_the_declared_content_type(self) -> None:
        assert resolve_format("application/pdf", "notes.txt") is DocumentFormat.PDF

    def test_ignores_content_type_parameters(self) -> None:
        assert resolve_format("text/plain; charset=utf-8", None) is DocumentFormat.PLAIN_TEXT

    def test_falls_back_to_the_file_extension(self) -> None:
        assert resolve_format("application/octet-stream", "report.pdf") is DocumentFormat.PDF

    def test_rejects_an_unsupported_format(self) -> None:
        with pytest.raises(UnsupportedFormatError):
            resolve_format("application/msword", "contract.docx")

    def test_a_traversal_style_filename_only_selects_a_parser(self) -> None:
        # The filename is never used as a path, so the worst case is picking the PDF parser.
        assert resolve_format(None, "../../etc/passwd.pdf") is DocumentFormat.PDF


class TestNormalizeText:
    def test_unifies_line_endings(self) -> None:
        assert normalize_text("first\r\nsecond\rthird") == "first\nsecond\nthird"

    def test_collapses_excess_blank_lines(self) -> None:
        assert normalize_text("a\n\n\n\n\nb") == "a\n\nb"

    def test_removes_control_characters_and_odd_spaces(self) -> None:
        assert normalize_text("a\x00b c") == "ab c"

    def test_preserves_turkish_characters(self) -> None:
        text = "Ölçüm şu şekilde yapılır: İstanbul'daki ağırlık değeri."
        assert normalize_text(text) == text


class TestPlainTextExtraction:
    def test_extracts_utf8_text_without_pages(self) -> None:
        document = extract_document("Belge içeriği.".encode(), content_type="text/plain")

        assert document.text == "Belge içeriği."
        assert document.pages == ()
        assert document.page_at(0) is None

    def test_decodes_windows_turkish_encoding(self) -> None:
        document = extract_document("Ağırlık ölçüsü".encode("cp1254"), filename="olcum.txt")

        assert document.text == "Ağırlık ölçüsü"

    def test_rejects_a_document_with_no_text(self) -> None:
        with pytest.raises(NoExtractableTextError):
            extract_document(b"   \n\n  ", content_type="text/plain")


class TestPdfExtraction:
    def test_extracts_text_from_every_page(self) -> None:
        pdf = build_pdf(["First page body.", "Second page body."])

        document = extract_document(pdf, content_type="application/pdf")

        assert "First page body." in document.text
        assert "Second page body." in document.text
        assert len(document.pages) == 2

    def test_page_offsets_locate_the_right_page(self) -> None:
        pdf = build_pdf(["Alpha content.", "Beta content."])

        document = extract_document(pdf, content_type="application/pdf")

        alpha_offset = document.text.index("Alpha")
        beta_offset = document.text.index("Beta")
        assert document.page_at(alpha_offset) == 1
        assert document.page_at(beta_offset) == 2

    def test_page_spans_match_the_extracted_text(self) -> None:
        pdf = build_pdf(["Alpha content.", "Beta content."])

        document = extract_document(pdf, content_type="application/pdf")

        first = document.pages[0]
        assert "Alpha" in document.text[first.char_start : first.char_end]

    def test_rejects_a_pdf_without_extractable_text(self) -> None:
        # Stands in for a scanned document: real pages, no text layer.
        pdf = build_pdf(["", ""])

        with pytest.raises(NoExtractableTextError):
            extract_document(pdf, content_type="application/pdf")

    def test_rejects_a_corrupt_pdf(self) -> None:
        with pytest.raises(CorruptDocumentError):
            extract_document(b"%PDF-1.4 not really a pdf", content_type="application/pdf")
