# Defines the embedding provider boundary and the vector conventions shared by every adapter.

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable


class EmbeddingError(Exception):
    """Raised when an embedding provider cannot produce usable vectors."""


@runtime_checkable
class EmbeddingProvider(Protocol):
    """What the pipeline needs from any embedding model.

    Passages and queries have separate methods because retrieval models are asymmetric: the
    stored text and the question are encoded differently, and mixing the two measurably
    degrades retrieval quality.
    """

    @property
    def dimensions(self) -> int: ...

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def normalize(vector: Sequence[float]) -> list[float]:
    """Scale a vector to unit length.

    Vectors are stored normalized so that cosine similarity reduces to a dot product and the
    scores from different providers stay on the same 0-to-1 scale.
    """
    magnitude = math.sqrt(sum(component * component for component in vector))
    if magnitude == 0.0:
        return [0.0] * len(vector)
    return [component / magnitude for component in vector]
