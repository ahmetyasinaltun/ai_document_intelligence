# Embedding provider that runs a multilingual model locally, with no API quota involved.

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol, cast

from app.embeddings.base import EmbeddingError, normalize

# The e5 family is trained with these markers and loses accuracy without them: the same text
# must be encoded as a passage when stored and as a query when searched.
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "


class TextEmbeddingBackend(Protocol):
    """The slice of the model runtime this adapter uses, so tests can substitute a stub."""

    def embed(self, documents: Sequence[str]) -> Iterable[Sequence[float]]: ...


class LocalEmbedder:
    """Runs a sentence-embedding model in this process.

    Embedding is the high-volume stage of the pipeline, so it runs locally: ingesting a single
    document produces hundreds of calls, which is exactly what hosted free tiers rate-limit.
    Running locally also keeps the test suite and the deployed image independent of any
    external service.

    The model runtime is imported lazily because it is an optional dependency, installed with
    ``uv sync --group local-embeddings``. Nothing is downloaded until the first embedding.
    """

    def __init__(
        self,
        model_name: str,
        dimensions: int,
        backend: TextEmbeddingBackend | None = None,
    ) -> None:
        self._model_name = model_name
        self._dimensions = dimensions
        self._backend = backend

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed([PASSAGE_PREFIX + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([QUERY_PREFIX + text])[0]

    def _embed(self, prepared: Sequence[str]) -> list[list[float]]:
        raw = list(self._resolve_backend().embed(prepared))
        if len(raw) != len(prepared):
            raise EmbeddingError(f"Model returned {len(raw)} vectors for {len(prepared)} inputs.")

        vectors: list[list[float]] = []
        for vector in raw:
            if len(vector) != self._dimensions:
                raise EmbeddingError(
                    f"Model {self._model_name} returned {len(vector)} dimensions, "
                    f"but the schema stores {self._dimensions}."
                )
            vectors.append(normalize(vector))
        return vectors

    def _resolve_backend(self) -> TextEmbeddingBackend:
        if self._backend is None:
            self._backend = self._load_model()
        return self._backend

    def _load_model(self) -> TextEmbeddingBackend:
        try:
            from fastembed import TextEmbedding
        except ImportError as error:  # pragma: no cover - depends on the optional install
            raise EmbeddingError(
                "The local embedding model is not installed. Run "
                "`uv sync --group local-embeddings`, or set APP_EMBEDDING_PROVIDER=fake."
            ) from error

        return cast(TextEmbeddingBackend, TextEmbedding(model_name=self._model_name))
