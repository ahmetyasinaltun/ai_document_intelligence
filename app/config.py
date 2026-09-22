# Centralized application settings, loaded from environment variables.

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EmbeddingProvider = Literal["local", "fake"]
GenerationProvider = Literal["gemini", "fake"]


class Settings(BaseSettings):
    """Every tunable value lives here so no module reads the environment directly."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="APP_",
        extra="ignore",
    )

    environment: Literal["local", "test", "production"] = "local"

    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5433/docintel"

    # Upload validation. Rejecting early keeps unparsable input out of the pipeline.
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    allowed_content_types: tuple[str, ...] = ("application/pdf", "text/plain")

    # Chunking. See app/chunking/chunker.py for the reasoning behind these numbers.
    chunk_max_tokens: int = Field(default=100, gt=0)
    chunk_overlap_tokens: int = Field(default=20, ge=0)
    chunk_min_tokens: int = Field(default=15, ge=0)

    # Keep chunk boundaries on the document's own section boundaries. Turn it off to measure
    # the alternative; the evaluation set is what decided the default.
    chunk_respect_sections: bool = True

    # Retrieval. The floor was calibrated on the evaluation set, and the sweep showed no
    # value that separates answerable from unanswerable questions: reaching zero false
    # acceptances needs 0.60, which loses 15 of 23 answerable questions. So the floor is
    # deliberately permissive and the model makes the final call. Measured end to end at
    # 0.25: all four unanswerable questions were declined, and no answer was given from a
    # passage that did not support it.
    retrieval_top_k: int = Field(default=5, gt=0)
    min_relevance_score: float = Field(default=0.25, ge=0.0, le=1.0)

    # Provider boundaries. Tests always run against the fake adapters.
    embedding_provider: EmbeddingProvider = "local"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dimensions: int = Field(default=384, gt=0)

    # Model weights land here instead of the system temp directory, which Windows clears and
    # which would cost a 220 MB download every time it does.
    model_cache_dir: str = ".model_cache"

    # Ordered fallback chain, newest first. Free-tier quota is counted per model, so each
    # entry is a separate daily allowance; the chain also absorbs the overload responses the
    # API returns regularly. Measured on this key: 3.8 and 3.5 answered 503 while 3.6 served
    # the same request, which is the failure a single-model setup would have surfaced as an
    # outage.
    generation_provider: GenerationProvider = "gemini"
    generation_models: tuple[str, ...] = (
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
    )
    generation_timeout_seconds: float = Field(default=30.0, gt=0)
    generation_max_output_tokens: int = Field(default=2048, gt=0)
    gemini_api_key: SecretStr | None = None

    @field_validator("chunk_overlap_tokens")
    @classmethod
    def overlap_must_be_smaller_than_chunk(cls, value: int, info: object) -> int:
        # An overlap at or above the chunk size would never advance the cursor.
        data = getattr(info, "data", {})
        max_tokens = data.get("chunk_max_tokens")
        if isinstance(max_tokens, int) and value >= max_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_max_tokens")
        return value


@lru_cache
def get_settings() -> Settings:
    """Cached so the environment is read once per process."""
    return Settings()
