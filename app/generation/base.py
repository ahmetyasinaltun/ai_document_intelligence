# The generation provider boundary: one request shape, and errors classified by retryability.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class GenerationError(Exception):
    """The request cannot succeed as sent. Trying a different model will not help."""


class RetryableModelError(GenerationError):
    """This model could not serve the request, but another one might.

    Quota exhaustion, a model withdrawn from the API, an overloaded backend and a timeout all
    land here. They are the cases where moving down the fallback chain is the right response,
    as opposed to a malformed request, which would fail identically everywhere.
    """


@dataclass(frozen=True)
class GenerationRequest:
    """Everything the provider needs, with instructions and evidence already separated."""

    system: str
    user: str
    response_schema: dict[str, Any] = field(default_factory=dict)
    temperature: float = 0.0
    max_output_tokens: int = 2048


@dataclass(frozen=True)
class GenerationResult:
    """The raw model output plus what it cost, before any parsing or validation."""

    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class GenerationProvider(Protocol):
    def generate(self, request: GenerationRequest) -> GenerationResult: ...
