# Estimates token counts so chunk sizes can be expressed in the unit the embedding model uses.

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol


class TokenCounter(Protocol):
    """Anything that can report how many tokens a piece of text costs."""

    def count(self, text: str) -> int: ...


@dataclass(frozen=True)
class ApproximateTokenCounter:
    """Deterministic word-based estimate, used until the embedding model's tokenizer is wired in.

    Chunk sizes must be decided in tokens because the embedding model has a hard input limit,
    but loading a real tokenizer would pull a heavy dependency into every test run. The
    estimate is deliberately conservative: subword tokenizers split Turkish agglutinative
    words into several pieces more often than English words, so over-estimating keeps chunks
    safely under the model limit rather than risking silent truncation.

    Two estimates are taken and the larger one wins. Counting words alone collapses on text
    with little whitespace, such as a table row exported without spaces or a long identifier,
    where a single "word" can be thousands of characters and would slip past the limit
    unnoticed. Counting characters alone underestimates text made of many short words.
    """

    tokens_per_word: float = 1.6
    characters_per_token: float = 3.5

    def count(self, text: str) -> int:
        stripped = text.strip()
        if not stripped:
            return 0

        by_words = len(stripped.split()) * self.tokens_per_word
        by_characters = len(stripped) / self.characters_per_token
        return math.ceil(max(by_words, by_characters))
