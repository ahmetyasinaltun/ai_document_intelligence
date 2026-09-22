# Selects the configured embedding provider and guards it against the stored vector width.

from __future__ import annotations

from app.config import Settings, get_settings
from app.db.models import EMBEDDING_DIMENSIONS
from app.embeddings.base import EmbeddingError, EmbeddingProvider
from app.embeddings.hashing import HashingEmbedder
from app.embeddings.local import LocalEmbedder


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

    if resolved.embedding_provider == "fake":
        return HashingEmbedder(dimensions=resolved.embedding_dimensions)

    return LocalEmbedder(
        model_name=resolved.embedding_model,
        dimensions=resolved.embedding_dimensions,
    )
