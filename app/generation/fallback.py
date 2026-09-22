# Tries a chain of models, moving on only for failures that a different model could survive.

from __future__ import annotations

from collections.abc import Sequence

from app.generation.base import (
    GenerationError,
    GenerationProvider,
    GenerationRequest,
    GenerationResult,
    RetryableModelError,
)
from app.observability import stage


class AllModelsFailedError(GenerationError):
    """Every model in the chain refused or was unavailable."""


class FallbackGenerator:
    """Calls each provider in order until one answers.

    Free-tier quotas are counted per model, so a chain of models is a chain of separate daily
    allowances. In practice the chain earns its keep for a second reason as well: the API
    returns 503 for an overloaded model often enough that a single-model setup would fail on a
    healthy key with quota to spare.

    Only ``RetryableModelError`` advances the chain. A malformed request or a blocked prompt
    fails identically on every model, and walking the whole chain would multiply the latency
    without changing the outcome.
    """

    def __init__(self, providers: Sequence[GenerationProvider]) -> None:
        if not providers:
            raise ValueError("A fallback chain needs at least one provider.")
        self._providers = list(providers)

    def generate(self, request: GenerationRequest) -> GenerationResult:
        attempts: list[str] = []

        for provider in self._providers:
            name = getattr(provider, "model", type(provider).__name__)
            try:
                with stage("generate", model=name) as measured:
                    result = provider.generate(request)
                    measured["input_tokens"] = result.input_tokens
                    measured["output_tokens"] = result.output_tokens
                    measured["attempt"] = len(attempts) + 1
                return result
            except RetryableModelError as error:
                attempts.append(f"{name}: {error}")

        raise AllModelsFailedError(
            "No model in the fallback chain could answer. " + " | ".join(attempts)
        )
