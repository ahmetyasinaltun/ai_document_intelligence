# Calls one Gemini model over its REST API and classifies failures for the fallback chain.

from __future__ import annotations

import json
from typing import Any

import httpx

from app.generation.base import (
    GenerationError,
    GenerationRequest,
    GenerationResult,
    RetryableModelError,
)

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Status codes where a different model can still serve the request. 429 is the free-tier quota,
# which is counted per model; 503 is an overloaded backend and is common in practice; 404 shows
# up when a model is withdrawn from the API, as happened to gemini-2.5-flash for new keys.
RETRYABLE_STATUS_CODES = frozenset({404, 408, 429, 500, 502, 503, 504})


class GeminiGenerator:
    """One model, one endpoint. The fallback logic lives outside this class on purpose.

    Keeping this adapter down to a single model means the provider-specific part is only the
    request shape and the error mapping, and the policy of what to try next stays provider
    agnostic and testable without any network.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._client = client

    @property
    def model(self) -> str:
        return self._model

    def generate(self, request: GenerationRequest) -> GenerationResult:
        response = self._post(self._build_body(request))
        return self._read(response)

    def _build_body(self, request: GenerationRequest) -> dict[str, Any]:
        config: dict[str, Any] = {
            "temperature": request.temperature,
            "maxOutputTokens": request.max_output_tokens,
        }
        if request.response_schema:
            # Structured output, so the reply is validated as JSON rather than parsed out of
            # prose. Format validity becomes a property of the request instead of a hope.
            config["responseMimeType"] = "application/json"
            config["responseSchema"] = request.response_schema

        return {
            "systemInstruction": {"parts": [{"text": request.system}]},
            "contents": [{"role": "user", "parts": [{"text": request.user}]}],
            "generationConfig": config,
        }

    def _post(self, body: dict[str, Any]) -> httpx.Response:
        client = self._client or httpx.Client(timeout=self._timeout)
        try:
            response = client.post(
                ENDPOINT.format(model=self._model),
                json=body,
                headers={
                    "x-goog-api-key": self._api_key,
                    "Content-Type": "application/json",
                },
            )
        except httpx.TimeoutException as error:
            raise RetryableModelError(f"{self._model} timed out.") from error
        except httpx.HTTPError as error:
            raise RetryableModelError(f"{self._model} could not be reached: {error}") from error
        finally:
            if self._client is None:
                client.close()

        if response.status_code in RETRYABLE_STATUS_CODES:
            raise RetryableModelError(
                f"{self._model} returned {response.status_code}: {_error_status(response)}"
            )
        if response.status_code >= 400:
            # A rejected request fails the same way on every model, so the chain stops here.
            raise GenerationError(
                f"{self._model} rejected the request with {response.status_code}: "
                f"{_error_status(response)}"
            )
        return response

    def _read(self, response: httpx.Response) -> GenerationResult:
        payload = response.json()
        candidates = payload.get("candidates") or []
        if not candidates:
            # No candidate usually means the prompt itself was blocked, which is about this
            # request rather than this model.
            raise GenerationError(f"{self._model} returned no candidates.")

        candidate = candidates[0]
        finish_reason = candidate.get("finishReason")
        text = "".join(
            part.get("text", "") for part in candidate.get("content", {}).get("parts", [])
        )

        if not text.strip():
            raise RetryableModelError(
                f"{self._model} returned empty content (finishReason={finish_reason})."
            )

        usage = payload.get("usageMetadata", {})
        return GenerationResult(
            text=text,
            model=self._model,
            input_tokens=usage.get("promptTokenCount"),
            output_tokens=usage.get("candidatesTokenCount"),
        )


def _error_status(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error", {}).get("status", response.reason_phrase))
    except (json.JSONDecodeError, ValueError):
        return response.reason_phrase
