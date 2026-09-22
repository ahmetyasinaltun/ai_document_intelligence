# Deterministic embedding provider used by tests and offline runs, with no model to download.

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import blake2b

_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class HashingEmbedder:
    """Maps words into a fixed-width vector using the hashing trick.

    This is not a semantic model: it captures word overlap, nothing more. That is deliberate.
    Tests need embeddings that are reproducible across machines and processes, and a provider
    that scores a passage sharing words with the query above one that does not is enough to
    exercise retrieval logic end to end.

    Hashes come from blake2b rather than the built-in ``hash``, which is randomized per
    process and would make stored vectors meaningless after a restart.
    """

    dimensions: int = 384

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        from app.embeddings.base import normalize

        vector = [0.0] * self.dimensions
        for word in _WORD.findall(text.casefold()):
            digest = blake2b(word.encode("utf-8"), digest_size=8).digest()
            position = int.from_bytes(digest[:4], "big") % self.dimensions
            # A sign bit taken from an independent part of the digest keeps unrelated words
            # from piling up in the same direction when they collide.
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[position] += sign

        return normalize(vector)
