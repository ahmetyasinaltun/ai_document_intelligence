# Loads the evaluation set: documents, questions, and the passage each question should find.

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

DEFAULT_DATASET = Path("evaluation/dataset.json")


class EvaluationDocument(BaseModel):
    id: str
    language: str
    filename: str
    text: str


class EvaluationQuestion(BaseModel):
    """One question and the evidence it is supposed to reach.

    ``expected_text`` is a distinctive phrase from the passage that answers the question, not
    a chunk id. Labelling by text keeps the set valid across changes to the chunking strategy,
    which is the whole point of having it: the comparison would be meaningless if the labels
    moved with the thing being compared.
    """

    id: str
    document_id: str
    question: str
    expected_text: str | None = None
    answerable: bool
    note: str | None = None

    @model_validator(mode="after")
    def answerable_questions_need_a_target(self) -> EvaluationQuestion:
        if self.answerable and not self.expected_text:
            raise ValueError(f"{self.id}: an answerable question needs expected_text")
        if not self.answerable and self.expected_text:
            raise ValueError(f"{self.id}: an unanswerable question must not have expected_text")
        return self


class EvaluationSet(BaseModel):
    description: str = ""
    documents: list[EvaluationDocument] = Field(min_length=1)
    questions: list[EvaluationQuestion] = Field(min_length=1)

    @model_validator(mode="after")
    def questions_must_reference_known_documents(self) -> EvaluationSet:
        known = {document.id for document in self.documents}
        for question in self.questions:
            if question.document_id not in known:
                raise ValueError(f"{question.id}: unknown document {question.document_id}")
        return self

    @model_validator(mode="after")
    def expected_text_must_occur_in_its_document(self) -> EvaluationSet:
        """A label that does not appear in the document would fail every run for no reason."""
        texts = {document.id: document.text for document in self.documents}
        for question in self.questions:
            if question.expected_text and question.expected_text not in texts[question.document_id]:
                raise ValueError(
                    f"{question.id}: expected_text does not occur in {question.document_id}"
                )
        return self

    @property
    def answerable(self) -> list[EvaluationQuestion]:
        return [question for question in self.questions if question.answerable]

    @property
    def unanswerable(self) -> list[EvaluationQuestion]:
        return [question for question in self.questions if not question.answerable]

    def document(self, document_id: str) -> EvaluationDocument:
        return next(document for document in self.documents if document.id == document_id)


def load_dataset(path: Path | None = None) -> EvaluationSet:
    resolved = path or DEFAULT_DATASET
    return EvaluationSet.model_validate(json.loads(resolved.read_text(encoding="utf-8")))
