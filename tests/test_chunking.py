# Tests chunk sizing, overlap, offset fidelity and page attribution.

from __future__ import annotations

from itertools import pairwise

import pytest

from app.chunking.chunker import ChunkingConfig, TextChunk, chunk_document
from app.chunking.token_counter import ApproximateTokenCounter
from app.ingestion.documents import ExtractedDocument, PageSpan

COUNTER = ApproximateTokenCounter()


def sentence(paragraph: int, position: int) -> str:
    return (
        f"Paragraph {paragraph} sentence {position} states a fact that the reader "
        f"is expected to be able to look up later."
    )


def paragraphs(count: int, sentences_per_paragraph: int = 6) -> str:
    """Prose-shaped filler: real documents have sentence boundaries, and chunking uses them."""
    return "\n\n".join(
        " ".join(sentence(index, position) for position in range(sentences_per_paragraph))
        for index in range(count)
    )


def document_from(text: str) -> ExtractedDocument:
    return ExtractedDocument(text=text)


class TestChunkingConfig:
    def test_rejects_an_overlap_that_would_stall_the_cursor(self) -> None:
        with pytest.raises(ValueError, match="overlap_tokens"):
            ChunkingConfig(max_tokens=100, overlap_tokens=100)

    def test_rejects_a_non_positive_chunk_size(self) -> None:
        with pytest.raises(ValueError, match="max_tokens"):
            ChunkingConfig(max_tokens=0)


class TestChunkDocument:
    def test_an_empty_document_produces_no_chunks(self) -> None:
        assert chunk_document(document_from("   \n\n ")) == []

    def test_a_short_document_produces_a_single_chunk(self) -> None:
        document = document_from("Kısa bir belge. Tek parça olmalı.")

        chunks = chunk_document(document)

        assert len(chunks) == 1
        assert chunks[0].text == document.text

    def test_a_long_document_is_split_into_several_chunks(self) -> None:
        document = document_from(paragraphs(12))

        chunks = chunk_document(document, ChunkingConfig(max_tokens=200, overlap_tokens=30))

        assert len(chunks) > 1

    def test_every_chunk_maps_back_to_the_source_text(self) -> None:
        document = document_from(paragraphs(12))

        for chunk in chunk_document(document, ChunkingConfig(max_tokens=200, overlap_tokens=30)):
            assert document.text[chunk.char_start : chunk.char_end] == chunk.text

    def test_chunks_respect_the_token_ceiling(self) -> None:
        config = ChunkingConfig(max_tokens=200, overlap_tokens=30)
        document = document_from(paragraphs(12))

        for chunk in chunk_document(document, config):
            assert COUNTER.count(chunk.text) <= config.max_tokens

    def test_consecutive_chunks_overlap(self) -> None:
        config = ChunkingConfig(max_tokens=200, overlap_tokens=60)
        document = document_from(paragraphs(12))

        chunks = chunk_document(document, config)

        assert len(chunks) > 1
        for previous, following in pairwise(chunks):
            assert following.char_start < previous.char_end

    def test_chunks_advance_through_the_document(self) -> None:
        config = ChunkingConfig(max_tokens=200, overlap_tokens=60)
        document = document_from(paragraphs(12))

        chunks = chunk_document(document, config)

        for previous, following in pairwise(chunks):
            assert following.char_start > previous.char_start
        assert chunks[-1].char_end == len(document.text)

    def test_indexes_are_sequential(self) -> None:
        chunks = chunk_document(
            document_from(paragraphs(12)), ChunkingConfig(max_tokens=200, overlap_tokens=30)
        )

        assert [chunk.index for chunk in chunks] == list(range(len(chunks)))

    def test_zero_overlap_is_supported(self) -> None:
        config = ChunkingConfig(max_tokens=200, overlap_tokens=0, min_tokens=0)
        document = document_from(paragraphs(12))

        chunks = chunk_document(document, config)

        for previous, following in pairwise(chunks):
            assert following.char_start >= previous.char_end

    def test_a_run_without_whitespace_is_still_split(self) -> None:
        config = ChunkingConfig(max_tokens=5, overlap_tokens=1, min_tokens=0)
        document = document_from("x" * 4000)

        chunks = chunk_document(document, config)

        assert len(chunks) > 1
        assert "".join(chunk.text for chunk in chunks).count("x") >= 4000

    def test_a_tiny_trailing_fragment_is_merged_into_the_previous_chunk(self) -> None:
        config = ChunkingConfig(max_tokens=100, overlap_tokens=10, min_tokens=40)
        document = document_from(paragraphs(3) + "\n\nSon.")

        chunks = chunk_document(document, config)

        assert chunks[-1].text.endswith("Son.")
        assert COUNTER.count(chunks[-1].text) >= config.min_tokens

    def test_text_without_sentence_boundaries_still_produces_valid_chunks(self) -> None:
        # A table exported without punctuation has no unit smaller than the paragraph, so no
        # overlap is possible. The chunks must still respect the ceiling and cover the text.
        config = ChunkingConfig(max_tokens=120, overlap_tokens=30, min_tokens=0)
        rows = "\n\n".join(
            " ".join(f"cell{row}-{column}" for column in range(40)) for row in range(6)
        )
        document = document_from(rows)

        chunks = chunk_document(document, config)

        assert len(chunks) > 1
        for chunk in chunks:
            assert COUNTER.count(chunk.text) <= config.max_tokens
        assert chunks[0].char_start == 0
        assert chunks[-1].char_end == len(document.text)


class TestPageAttribution:
    def build_paged_document(self) -> ExtractedDocument:
        first = paragraphs(4)
        second = paragraphs(4)
        text = first + "\n\n" + second
        return ExtractedDocument(
            text=text,
            pages=(
                PageSpan(page_number=1, char_start=0, char_end=len(first)),
                PageSpan(page_number=2, char_start=len(first) + 2, char_end=len(text)),
            ),
        )

    def test_chunks_carry_the_page_they_start_and_end_on(self) -> None:
        document = self.build_paged_document()

        chunks = chunk_document(document, ChunkingConfig(max_tokens=150, overlap_tokens=20))

        assert chunks[0].page_start == 1
        assert chunks[-1].page_end == 2
        for chunk in chunks:
            assert chunk.page_start is not None
            assert chunk.page_end is not None
            assert chunk.page_start <= chunk.page_end

    def test_an_unpaged_document_reports_no_page(self) -> None:
        chunks: list[TextChunk] = chunk_document(document_from(paragraphs(4)))

        assert all(chunk.page_start is None and chunk.page_end is None for chunk in chunks)
