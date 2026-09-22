# Exercises the real embedding model against Turkish and English text. Deselected by default.

from __future__ import annotations

from collections.abc import Sequence

import pytest

from app.config import Settings
from app.embeddings.local import LocalEmbedder

# Downloads ~220 MB on first run, so this never runs as part of the normal suite. Run it with
# `uv run pytest -m model` after `uv sync --group local-embeddings`.
pytestmark = pytest.mark.model

PASSAGES = [
    "Yıllık izin hakkı, çalışanın kıdemine göre 14 ile 26 gün arasında değişir.",
    "Fazla mesai ücreti normal saat ücretinin yüzde elli fazlasıyla ödenir.",
    "Şirket aracı yalnızca görev kapsamında kullanılabilir ve yakıt gideri karşılanır.",
    "The company reimburses travel expenses within thirty days of the request.",
    "Kediler günün büyük bölümünü uyuyarak geçirir.",
]

ANNUAL_LEAVE, OVERTIME, COMPANY_CAR, REIMBURSEMENT, CATS = range(5)


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


@pytest.fixture(scope="module")
def embedder() -> LocalEmbedder:
    pytest.importorskip("fastembed", reason="Run `uv sync --group local-embeddings` first.")
    settings = Settings()
    return LocalEmbedder(
        model_name=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        cache_dir=settings.model_cache_dir,
    )


@pytest.fixture(scope="module")
def passage_vectors(embedder: LocalEmbedder) -> list[list[float]]:
    return embedder.embed_passages(PASSAGES)


def best_match(
    embedder: LocalEmbedder, passage_vectors: list[list[float]], question: str
) -> tuple[int, float]:
    query = embedder.embed_query(question)
    scores = [cosine(query, vector) for vector in passage_vectors]
    best = max(range(len(scores)), key=scores.__getitem__)
    return best, scores[best]


class TestRealModel:
    def test_produces_vectors_of_the_configured_width(
        self, passage_vectors: list[list[float]]
    ) -> None:
        assert all(len(vector) == 384 for vector in passage_vectors)

    @pytest.mark.parametrize(
        ("question", "expected"),
        [
            ("Çalışanlar kaç gün yıllık izin kullanabilir?", ANNUAL_LEAVE),
            ("izin süresi ne kadar", ANNUAL_LEAVE),
            ("Mesai saatleri dışında çalışınca ne kadar ödeme yapılır?", OVERTIME),
            ("Şirket arabasını özel işlerimde kullanabilir miyim?", COMPANY_CAR),
        ],
    )
    def test_a_turkish_question_finds_the_turkish_passage(
        self,
        embedder: LocalEmbedder,
        passage_vectors: list[list[float]],
        question: str,
        expected: int,
    ) -> None:
        best, _ = best_match(embedder, passage_vectors, question)

        assert best == expected

    def test_an_english_question_finds_the_english_passage(
        self, embedder: LocalEmbedder, passage_vectors: list[list[float]]
    ) -> None:
        # The model is multilingual, so a question and its answer need not share a language.
        best, _ = best_match(embedder, passage_vectors, "How long does expense reimbursement take?")

        assert best == REIMBURSEMENT

    def test_an_unrelated_question_scores_below_the_relevance_floor(
        self, embedder: LocalEmbedder, passage_vectors: list[list[float]]
    ) -> None:
        # This is what the floor is for: the closest passage still is not evidence.
        _, score = best_match(embedder, passage_vectors, "Roma İmparatorluğu ne zaman kuruldu?")

        assert score < Settings().min_relevance_score

    def test_a_matching_question_scores_above_the_relevance_floor(
        self, embedder: LocalEmbedder, passage_vectors: list[list[float]]
    ) -> None:
        _, score = best_match(embedder, passage_vectors, "yıllık izin kaç gün")

        assert score >= Settings().min_relevance_score
