# Answers a question from retrieved evidence, and refuses when the evidence does not support one.

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ValidationError

from app.generation.base import (
    GenerationError,
    GenerationProvider,
    GenerationRequest,
    GenerationResult,
)
from app.generation.prompt import RESPONSE_SCHEMA, SYSTEM_PROMPT, build_user_prompt
from app.retrieval.models import RetrievalResult, ScoredChunk, SourceReference
from app.retrieval.service import RetrievalService


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    GENERATION_FAILED = "generation_failed"


class ModelReply(BaseModel):
    """The shape the model is required to return, so validity is checked and not assumed."""

    sufficient: bool
    answer: str
    used_sources: list[int] = []


class Answer(BaseModel):
    """An answer and the passages it rests on.

    ``sources`` only ever contains references the retrieval step produced. The model chooses
    which of them it used; it cannot contribute a reference of its own.
    """

    question: str
    status: AnswerStatus
    text: str
    sources: list[SourceReference]
    model: str | None = None
    note: str | None = None
    retrieval: RetrievalResult

    @property
    def is_grounded(self) -> bool:
        return self.status is AnswerStatus.ANSWERED and bool(self.sources)


@dataclass
class AnswerService:
    """Retrieval, then generation, then validation of what came back.

    Two things are deliberately not delegated to the model. Whether there is any evidence at
    all is decided before it is called, and which sources a citation may point at is decided
    after. What the model contributes is the wording of the answer.
    """

    retrieval: RetrievalService
    generator: GenerationProvider
    max_output_tokens: int = 2048

    def answer(self, document_id: uuid.UUID, question: str) -> Answer:
        result = self.retrieval.search(document_id, question)

        if not result.has_evidence:
            # No model call at all. Nothing it could produce would be grounded, and on a free
            # tier the cheapest request is the one that is never sent.
            return self._refuse(
                result,
                text="The document does not contain enough information to answer this question.",
                note=f"Retrieval reported {result.status.value}.",
            )

        request = GenerationRequest(
            system=SYSTEM_PROMPT,
            user=build_user_prompt(result.query, result.chunks),
            response_schema=RESPONSE_SCHEMA,
            max_output_tokens=self.max_output_tokens,
        )

        try:
            generated = self.generator.generate(request)
        except GenerationError as error:
            return Answer(
                question=result.query,
                status=AnswerStatus.GENERATION_FAILED,
                text="",
                sources=[],
                retrieval=result,
                note=str(error),
            )

        return self._validate(result, generated)

    def _validate(self, result: RetrievalResult, generated: GenerationResult) -> Answer:
        try:
            reply = ModelReply.model_validate(json.loads(generated.text))
        except (json.JSONDecodeError, ValidationError) as error:
            return Answer(
                question=result.query,
                status=AnswerStatus.GENERATION_FAILED,
                text="",
                sources=[],
                model=generated.model,
                retrieval=result,
                note=f"The model did not return the required response shape: {error}",
            )

        if not reply.sufficient:
            return self._refuse(
                result,
                text=reply.answer or "The document does not answer this question.",
                note="The model reported the evidence as insufficient.",
                model=generated.model,
            )

        sources = _cited_sources(reply.used_sources, result.chunks)
        if not sources:
            # An answer that cites nothing is not grounded, whatever it claims. Returning it
            # would present an unverifiable statement in the same format as a verifiable one.
            return self._refuse(
                result,
                text="The document does not contain enough information to answer this question.",
                note="The answer cited no retrieved passage, so it could not be grounded.",
                model=generated.model,
            )

        return Answer(
            question=result.query,
            status=AnswerStatus.ANSWERED,
            text=reply.answer,
            sources=sources,
            model=generated.model,
            retrieval=result,
        )

    @staticmethod
    def _refuse(
        result: RetrievalResult,
        *,
        text: str,
        note: str,
        model: str | None = None,
    ) -> Answer:
        return Answer(
            question=result.query,
            status=AnswerStatus.INSUFFICIENT_EVIDENCE,
            text=text,
            sources=[],
            model=model,
            retrieval=result,
            note=note,
        )


def _cited_sources(cited: list[int], chunks: list[ScoredChunk]) -> list[SourceReference]:
    """Map the ids the model cited back to real references, discarding anything else.

    Ids are 1-based positions in the evidence it was shown. An id outside that range is not a
    source, it is a hallucinated citation, so it is dropped rather than repaired.
    """
    references: list[SourceReference] = []
    seen: set[int] = set()

    for position in cited:
        if position in seen or not 1 <= position <= len(chunks):
            continue
        seen.add(position)
        references.append(chunks[position - 1].as_reference())

    return references
