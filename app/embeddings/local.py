# Embedding provider that runs a multilingual model locally, with no API quota involved.

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

from app.embeddings.base import EmbeddingError, normalize


@dataclass(frozen=True)
class PrefixStrategy:
    """Markers a model expects in front of stored text and in front of a question.

    Whether a model wants them is a property of how it was trained, not a preference. The e5
    family is trained with these markers and loses accuracy without them. A symmetric model
    such as the MiniLM paraphrase family was trained without them, and adding them there
    injects tokens the model never saw, which degrades its output instead of improving it.
    """

    passage: str = ""
    query: str = ""


E5_PREFIXES = PrefixStrategy(passage="passage: ", query="query: ")
NO_PREFIXES = PrefixStrategy()


def prefixes_for(model_name: str) -> PrefixStrategy:
    return E5_PREFIXES if "e5" in model_name.lower() else NO_PREFIXES


# How many tokens each model actually reads. Anything past this is dropped during encoding
# with no error and no warning: the vector comes back looking perfectly normal, and the text
# beyond the limit is simply not searchable. Chunk sizing has to stay below these numbers.
MODEL_INPUT_TOKENS = {
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 128,
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": 128,
    "intfloat/multilingual-e5-large": 512,
    "BAAI/bge-small-en-v1.5": 512,
}

# Assumed for an unlisted model. Guessing low risks smaller chunks; guessing high risks
# silently losing text, so the default is the smaller mistake.
UNKNOWN_MODEL_INPUT_TOKENS = 128


def input_limit_for(model_name: str) -> int:
    return MODEL_INPUT_TOKENS.get(model_name, UNKNOWN_MODEL_INPUT_TOKENS)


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
        cache_dir: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._dimensions = dimensions
        self._backend = backend
        self._cache_dir = cache_dir
        self._prefixes = prefixes_for(model_name)

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed([self._prefixes.passage + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self._prefixes.query + text])[0]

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

        return cast(
            TextEmbeddingBackend,
            TextEmbedding(model_name=self._model_name, cache_dir=self._cache_dir),
        )
