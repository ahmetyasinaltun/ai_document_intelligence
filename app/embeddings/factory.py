# Selects the configured embedding provider and guards it against the stored vector width.

from __future__ import annotations

from app.config import Settings, get_settings
from app.db.models import EMBEDDING_DIMENSIONS
from app.embeddings.base import EmbeddingError, EmbeddingProvider
from app.embeddings.hashing import HashingEmbedder
from app.embeddings.local import LocalEmbedder, input_limit_for

# Chunks are measured with an estimator, not the model's own tokenizer, so the configured
# maximum must stay clear of the real limit rather than touch it.
CHUNK_BUDGET_OF_MODEL_LIMIT = 0.85


def build_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Build the provider named in configuration.

    The dimension check runs here rather than at query time. A provider whose output does not
    match the vector column would otherwise fail on the first insert, after the document has
    already been parsed and chunked.
    """
    resolved = settings or get_settings()

    if resolved.embedding_dimensions != EMBEDDING_DIMENSIONS:
        raise EmbeddingError(
            f"Configured embedding size {resolved.embedding_dimensions} does not match the "
            f"stored vector width {EMBEDDING_DIMENSIONS}. Changing it requires a migration."
        )

    validate_chunking_fits_model(resolved)

    if resolved.embedding_provider == "fake":
        return HashingEmbedder(dimensions=resolved.embedding_dimensions)

    return LocalEmbedder(
        model_name=resolved.embedding_model,
        dimensions=resolved.embedding_dimensions,
        cache_dir=resolved.model_cache_dir,
    )


def validate_chunking_fits_model(settings: Settings) -> None:
    """Refuse a chunk size the embedding model would quietly truncate.

    This check exists because the failure it prevents is invisible: oversized chunks are
    embedded successfully, stored successfully, and simply never match anything that was
    written past the model's input limit.
    """
    limit = input_limit_for(settings.embedding_model)
    budget = int(limit * CHUNK_BUDGET_OF_MODEL_LIMIT)

    if settings.chunk_max_tokens > budget:
        raise EmbeddingError(
            f"chunk_max_tokens={settings.chunk_max_tokens} exceeds the usable budget of "
            f"{budget} tokens for {settings.embedding_model}, which reads at most {limit}. "
            "Text past that limit is dropped during embedding without any error."
        )
