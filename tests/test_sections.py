# Tests that chunk boundaries follow document structure, and behave when there is none.

from __future__ import annotations

from app.chunking.chunker import ChunkingConfig, chunk_document
from app.ingestion.documents import ExtractedDocument

HANDBOOK = """Personel El Kitabı

Yıllık İzin
Çalışanların yıllık ücretli izin hakkı kıdemlerine göre belirlenir. İzin talepleri en az iki
hafta önce yöneticiye bildirilmelidir.

Fazla Mesai
Fazla mesai ücreti normal saat ücretinin yüzde elli fazlasıyla ödenir.

Masraf İadesi
Seyahat masrafları belge sunulduktan sonra otuz gün içinde iade edilir.
"""

SECTIONED = ChunkingConfig(max_tokens=100, overlap_tokens=20, min_tokens=0)
FLAT = ChunkingConfig(max_tokens=100, overlap_tokens=20, min_tokens=0, respect_sections=False)


def chunks_of(text: str, config: ChunkingConfig) -> list[str]:
    return [chunk.text for chunk in chunk_document(ExtractedDocument(text=text), config)]


class TestSectionBoundaries:
    def test_a_chunk_never_spans_two_headings(self) -> None:
        # The measured failure this prevents: a passage sharing a chunk with unrelated
        # sections ranks below chunks that do not answer the question at all.
        for chunk in chunks_of(HANDBOOK, SECTIONED):
            assert not ("Fazla Mesai" in chunk and "Masraf İadesi" in chunk)

    def test_each_section_keeps_its_heading(self) -> None:
        overtime = next(chunk for chunk in chunks_of(HANDBOOK, SECTIONED) if "yüzde elli" in chunk)

        assert overtime.startswith("Fazla Mesai")

    def test_turning_it_off_allows_wider_chunks(self) -> None:
        assert len(chunks_of(HANDBOOK, FLAT)) < len(chunks_of(HANDBOOK, SECTIONED))

    def test_a_title_without_a_body_joins_the_section_below_it(self) -> None:
        # "Personel El Kitabı" introduces nothing of its own, so a chunk of just the title
        # would be an embedding of a name with no content.
        first = chunks_of(HANDBOOK, SECTIONED)[0]

        assert first.startswith("Personel El Kitabı")
        assert "Yıllık İzin" in first


class TestDocumentsWithoutStructure:
    def test_prose_without_headings_is_treated_as_one_section(self) -> None:
        prose = (
            "Bu belge hiçbir başlık içermez ve baştan sona düz metin olarak devam eder. "
            "İkinci cümle de aynı paragrafın parçasıdır."
        )

        assert chunks_of(prose, SECTIONED) == chunks_of(prose, FLAT)

    def test_a_long_section_is_still_split_by_the_token_budget(self) -> None:
        body = " ".join(f"Cümle {index} bu bölümün gövdesinde yer alır." for index in range(60))
        document = f"Uzun Bölüm\n{body}"

        chunks = chunks_of(document, SECTIONED)

        assert len(chunks) > 1

    def test_offsets_still_resolve_against_the_source(self) -> None:
        document = ExtractedDocument(text=HANDBOOK)

        for chunk in chunk_document(document, SECTIONED):
            assert document.text[chunk.char_start : chunk.char_end] == chunk.text

    def test_every_section_is_covered(self) -> None:
        joined = " ".join(chunks_of(HANDBOOK, SECTIONED))

        for heading in ("Yıllık İzin", "Fazla Mesai", "Masraf İadesi"):
            assert heading in joined

    def test_a_line_ending_in_punctuation_is_not_a_heading(self) -> None:
        # Otherwise the first sentence of any paragraph would start a new section.
        document = "Kısa bir cümle.\nDevamında ikinci bir cümle gelir."

        assert len(chunks_of(document, SECTIONED)) == 1
