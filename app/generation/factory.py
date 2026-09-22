# Builds the configured generation provider, including the model fallback chain.

from __future__ import annotations

from app.config import Settings, get_settings
from app.generation.base import GenerationError, GenerationProvider
from app.generation.fake import FakeGenerator
from app.generation.fallback import FallbackGenerator
from app.generation.gemini import GeminiGenerator


def build_generation_provider(settings: Settings | None = None) -> GenerationProvider:
    """Assemble the provider named in configuration.

    The hosted chain is ordered newest first. Each entry is a separate free-tier allowance,
    because the quota is counted per model, and each is also a hedge against the overload
    responses the API returns often enough to matter.
    """
    resolved = settings or get_settings()

    if resolved.generation_provider == "fake":
        return FakeGenerator()

    key = resolved.gemini_api_key.get_secret_value() if resolved.gemini_api_key else ""
    if not key:
        raise GenerationError(
            "APP_GEMINI_API_KEY is not set. Set it, or use APP_GENERATION_PROVIDER=fake."
        )

    return FallbackGenerator(
        [
            GeminiGenerator(
                model=model,
                api_key=key,
                timeout_seconds=resolved.generation_timeout_seconds,
            )
            for model in resolved.generation_models
        ]
    )
