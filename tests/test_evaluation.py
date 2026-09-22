# Tests the evaluation machinery itself, since a wrong metric is worse than no metric.

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.chunking.chunker import ChunkingConfig
from app.config import Settings
from app.evaluation.dataset import EvaluationSet, load_dataset
from app.evaluation.metrics import (
    QuestionOutcome,
    build_report,
    score_question,
    sweep_thresholds,
)
from app.evaluation.runner import run_retrieval_evaluation
from app.retrieval.models import RetrievalResult, RetrievalStatus

DATASET = Path("evaluation/dataset.json")


def result(status: RetrievalStatus, best: float | None = 0.6) -> RetrievalResult:
    return RetrievalResult(
        query="soru",
        status=status,
        chunks=[],
        top_k=5,
        min_relevance_score=0.25,
        candidates_considered=3,
        best_score=best,
    )


def outcome(
    *,
    answerable: bool,
    rank: int | None,
    status: RetrievalStatus,
    best: float = 0.6,
    expected_score: float | None = 0.6,
) -> QuestionOutcome:
    return QuestionOutcome(
        question_id="q",
        answerable=answerable,
        rank_of_expected=rank,
        status=status,
        best_score=best,
        score_of_expected=expected_score,
    )


class TestDataset:
    def test_the_shipped_dataset_loads(self) -> None:
        dataset = load_dataset(DATASET)

        assert dataset.documents
        assert dataset.answerable and dataset.unanswerable

    def test_every_label_occurs_in_its_document(self) -> None:
        # A label that does not appear would fail every run for a reason that is not the
        # system's fault, so the loader refuses it.
        dataset = load_dataset(DATASET)

        for question in dataset.answerable:
            document = dataset.document(question.document_id)
            assert question.expected_text is not None
            assert question.expected_text in document.text

    def test_an_answerable_question_needs_a_label(self) -> None:
        with pytest.raises(ValidationError, match="expected_text"):
            EvaluationSet.model_validate(
                {
                    "documents": [{"id": "d", "language": "tr", "filename": "d.txt", "text": "x"}],
                    "questions": [
                        {"id": "q", "document_id": "d", "question": "?", "answerable": True}
                    ],
                }
            )

    def test_an_unanswerable_question_must_not_have_one(self) -> None:
        with pytest.raises(ValidationError):
            EvaluationSet.model_validate(
                {
                    "documents": [{"id": "d", "language": "tr", "filename": "d.txt", "text": "x"}],
                    "questions": [
                        {
                            "id": "q",
                            "document_id": "d",
                            "question": "?",
                            "answerable": False,
                            "expected_text": "x",
                        }
                    ],
                }
            )

    def test_a_question_cannot_reference_a_missing_document(self) -> None:
        with pytest.raises(ValidationError, match="unknown document"):
            EvaluationSet.model_validate(
                {
                    "documents": [{"id": "d", "language": "tr", "filename": "d.txt", "text": "x"}],
                    "questions": [
                        {
                            "id": "q",
                            "document_id": "other",
                            "question": "?",
                            "answerable": False,
                        }
                    ],
                }
            )


class TestScoring:
    def test_the_rank_of_the_labelled_passage_is_found_by_text(self) -> None:
        scored = score_question(
            "q",
            answerable=True,
            expected_text="yüzde elli",
            result=result(RetrievalStatus.EVIDENCE_FOUND),
            candidates=[("alakasız", 0.7), ("ücret yüzde elli fazlasıyla", 0.6)],
        )

        assert scored.rank_of_expected == 2
        assert scored.reciprocal_rank == pytest.approx(0.5)
        assert scored.score_of_expected == pytest.approx(0.6)

    def test_a_passage_that_never_appears_scores_zero(self) -> None:
        scored = score_question(
            "q",
            answerable=True,
            expected_text="bulunmayan metin",
            result=result(RetrievalStatus.EVIDENCE_FOUND),
            candidates=[("alakasız", 0.7)],
        )

        assert scored.found is False
        assert scored.reciprocal_rank == 0.0

    def test_a_refused_answerable_question_counts_as_a_false_refusal(self) -> None:
        assert outcome(answerable=True, rank=1, status=RetrievalStatus.LOW_RELEVANCE).false_refusal

    def test_an_accepted_unanswerable_question_counts_as_a_false_acceptance(self) -> None:
        assert outcome(
            answerable=False, rank=None, status=RetrievalStatus.EVIDENCE_FOUND
        ).false_acceptance


class TestReport:
    def test_recall_and_rank_are_computed_over_answerable_questions_only(self) -> None:
        report = build_report(
            "test",
            [
                outcome(answerable=True, rank=1, status=RetrievalStatus.EVIDENCE_FOUND),
                outcome(answerable=True, rank=None, status=RetrievalStatus.LOW_RELEVANCE),
                outcome(answerable=False, rank=None, status=RetrievalStatus.LOW_RELEVANCE),
            ],
            chunk_count=9,
        )

        assert report.answerable == 2
        assert report.recall_at_k == pytest.approx(0.5)
        assert report.mean_reciprocal_rank == pytest.approx(0.5)
        assert report.chunk_count == 9

    def test_questions_that_were_never_retrieved_are_named(self) -> None:
        report = build_report(
            "test",
            [outcome(answerable=True, rank=None, status=RetrievalStatus.LOW_RELEVANCE)],
            chunk_count=1,
        )

        assert report.misses == ["q"]


class TestThresholdSweep:
    def test_a_higher_floor_trades_acceptances_for_refusals(self) -> None:
        outcomes = [
            outcome(
                answerable=True,
                rank=1,
                status=RetrievalStatus.EVIDENCE_FOUND,
                expected_score=0.30,
            ),
            outcome(
                answerable=False,
                rank=None,
                status=RetrievalStatus.EVIDENCE_FOUND,
                best=0.40,
                expected_score=None,
            ),
        ]

        sweep = {point.threshold: point for point in sweep_thresholds(outcomes)}

        assert sweep[0.25].false_refusals == 0
        assert sweep[0.25].false_acceptances == 1
        assert sweep[0.45].false_refusals == 1
        assert sweep[0.45].false_acceptances == 0

    def test_the_sweep_covers_the_whole_usable_range(self) -> None:
        sweep = sweep_thresholds(
            [outcome(answerable=True, rank=1, status=RetrievalStatus.EVIDENCE_FOUND)]
        )

        assert sweep[0].threshold == pytest.approx(0.05)
        assert sweep[-1].threshold == pytest.approx(0.80)


class TestRunnerWithoutTheRealModel:
    def test_the_whole_evaluation_runs_on_the_deterministic_provider(self) -> None:
        # The numbers are meaningless with a word-overlap embedder; the point is that the
        # harness ingests, searches and scores without a database, a network or a key.
        dataset = EvaluationSet.model_validate(json.loads(DATASET.read_text(encoding="utf-8")))
        settings = Settings(environment="test", embedding_provider="fake")

        report = run_retrieval_evaluation(
            dataset,
            settings,
            label="fake provider",
            chunking=ChunkingConfig(max_tokens=100, overlap_tokens=20),
        )

        assert report.questions == len(dataset.questions)
        assert report.chunk_count > 0
        assert 0.0 <= report.recall_at_k <= 1.0
