# Tests the embedding provider boundary: determinism, asymmetry and the dimension guard.

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import pytest

from app.config import Settings
from app.embeddings.base import EmbeddingError, EmbeddingProvider, normalize
from app.embeddings.factory import build_embedding_provider, validate_chunking_fits_model
from app.embeddings.hashing import HashingEmbedder
from app.embeddings.local import (
    E5_PREFIXES,
    UNKNOWN_MODEL_INPUT_TOKENS,
    LocalEmbedder,
    input_limit_for,
    prefixes_for,
)


class StubBackend:
    """Stands in for the model runtime, recording exactly what it was asked to encode."""

    def __init__(self, dimensions: int = 4, scale: float = 1.0) -> None:
        self.dimensions = dimensions
        self.scale = scale
        self.seen: list[str] = []

    def embed(self, documents: Sequence[str]) -> Iterable[Sequence[float]]:
        self.seen.extend(documents)
        return [[self.scale] * self.dimensions for _ in documents]


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


class TestNormalize:
    def test_scales_to_unit_length(self) -> None:
        assert math.isclose(math.sqrt(sum(c * c for c in normalize([3.0, 4.0]))), 1.0)

    def test_a_zero_vector_stays_zero(self) -> None:
        assert normalize([0.0, 0.0]) == [0.0, 0.0]


class TestHashingEmbedder:
    def test_satisfies_the_provider_protocol(self) -> None:
        assert isinstance(HashingEmbedder(dimensions=16), EmbeddingProvider)

    def test_is_deterministic_across_calls(self) -> None:
        embedder = HashingEmbedder(dimensions=64)

        assert embedder.embed_query("ölçüm raporu") == embedder.embed_query("ölçüm raporu")

    def test_produces_unit_vectors_of_the_configured_width(self) -> None:
        embedder = HashingEmbedder(dimensions=32)

        vector = embedder.embed_query("some text")

        assert len(vector) == 32
        assert math.isclose(math.sqrt(sum(c * c for c in vector)), 1.0)

    def test_shared_words_score_higher_than_unrelated_text(self) -> None:
        embedder = HashingEmbedder(dimensions=384)
        query = embedder.embed_query("annual revenue of the company")
        related, unrelated = embedder.embed_passages(
            [
                "The annual revenue of the company grew last year.",
                "Cats sleep for most of the day.",
            ]
        )

        assert cosine(query, related) > cosine(query, unrelated)

    def test_embeds_every_passage_in_the_batch(self) -> None:
        vectors = HashingEmbedder(dimensions=16).embed_passages(["one", "two", "three"])

        assert len(vectors) == 3

    def test_text_without_words_yields_a_zero_vector(self) -> None:
        assert set(HashingEmbedder(dimensions=8).embed_query("!!! ???")) == {0.0}


class TestLocalEmbedder:
    def test_an_e5_model_marks_passages_and_queries_differently(self) -> None:
        backend = StubBackend()
        embedder = LocalEmbedder("intfloat/multilingual-e5-small", dimensions=4, backend=backend)

        embedder.embed_passages(["stored text"])
        embedder.embed_query("asked question")

        assert backend.seen == [
            f"{E5_PREFIXES.passage}stored text",
            f"{E5_PREFIXES.query}asked question",
        ]

    def test_a_symmetric_model_receives_the_text_unchanged(self) -> None:
        # Adding e5 markers to a model trained without them injects tokens it never saw.
        backend = StubBackend()
        embedder = LocalEmbedder(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            dimensions=4,
            backend=backend,
        )

        embedder.embed_passages(["stored text"])
        embedder.embed_query("asked question")

        assert backend.seen == ["stored text", "asked question"]

    def test_prefixes_are_chosen_by_model_family(self) -> None:
        assert prefixes_for("intfloat/multilingual-e5-large") == E5_PREFIXES
        assert prefixes_for("BAAI/bge-small-en-v1.5").passage == ""

    def test_normalizes_whatever_the_model_returns(self) -> None:
        embedder = LocalEmbedder("test-model", dimensions=4, backend=StubBackend(scale=7.0))

        vector = embedder.embed_query("text")

        assert math.isclose(math.sqrt(sum(c * c for c in vector)), 1.0)

    def test_an_empty_batch_does_not_call_the_model(self) -> None:
        backend = StubBackend()
        embedder = LocalEmbedder("test-model", dimensions=4, backend=backend)

        assert embedder.embed_passages([]) == []
        assert backend.seen == []

    def test_rejects_a_model_whose_output_does_not_fit_the_schema(self) -> None:
        embedder = LocalEmbedder("test-model", dimensions=384, backend=StubBackend(dimensions=4))

        with pytest.raises(EmbeddingError, match="dimensions"):
            embedder.embed_query("text")


class TestFactory:
    def test_builds_the_deterministic_provider_when_configured(self) -> None:
        provider = build_embedding_provider(Settings(embedding_provider="fake"))

        assert isinstance(provider, HashingEmbedder)

    def test_refuses_a_width_the_schema_cannot_store(self) -> None:
        settings = Settings(embedding_provider="fake", embedding_dimensions=768)

        with pytest.raises(EmbeddingError, match="migration"):
            build_embedding_provider(settings)


class TestChunkingFitsModel:
    def test_accepts_the_default_configuration(self) -> None:
        validate_chunking_fits_model(Settings())

    def test_refuses_a_chunk_size_the_model_would_truncate(self) -> None:
        # The failure this prevents is silent: oversized chunks embed and store without error,
        # and only the text past the model's limit stops being searchable.
        with pytest.raises(EmbeddingError, match="dropped during embedding"):
            validate_chunking_fits_model(Settings(chunk_max_tokens=400))

    def test_knows_the_limit_of_the_configured_model(self) -> None:
        assert input_limit_for("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") == 128
        assert input_limit_for("intfloat/multilingual-e5-large") == 512

    def test_assumes_the_smaller_limit_for_an_unknown_model(self) -> None:
        assert input_limit_for("some/unlisted-model") == UNKNOWN_MODEL_INPUT_TOKENS
