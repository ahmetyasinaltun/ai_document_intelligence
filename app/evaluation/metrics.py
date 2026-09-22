# Turns per-question retrieval outcomes into the numbers that justify a change.

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from app.retrieval.models import RetrievalResult, RetrievalStatus


@dataclass(frozen=True)
class QuestionOutcome:
    """What happened for one question, before any aggregation."""

    question_id: str
    answerable: bool
    rank_of_expected: int | None
    status: RetrievalStatus
    best_score: float
    score_of_expected: float | None

    @property
    def found(self) -> bool:
        return self.rank_of_expected is not None

    @property
    def reciprocal_rank(self) -> float:
        return 0.0 if self.rank_of_expected is None else 1.0 / self.rank_of_expected

    @property
    def false_refusal(self) -> bool:
        """An answerable question the system declined to treat as answerable."""
        return self.answerable and self.status is not RetrievalStatus.EVIDENCE_FOUND

    @property
    def false_acceptance(self) -> bool:
        """An unanswerable question the system presented evidence for."""
        return not self.answerable and self.status is RetrievalStatus.EVIDENCE_FOUND


class ThresholdPoint(BaseModel):
    """What the floor would cost and buy if it were set here."""

    threshold: float
    false_refusals: int
    false_acceptances: int

    @property
    def total_errors(self) -> int:
        return self.false_refusals + self.false_acceptances


class EvaluationReport(BaseModel):
    """Aggregate retrieval quality, with enough detail to act on.

    Recall and MRR are measured over the candidates retrieval returned, before the relevance
    floor. The floor is scored separately as false refusals and false acceptances, because
    mixing the two hides which of the two knobs is responsible for a bad number.
    """

    label: str
    questions: int
    answerable: int
    chunk_count: int
    recall_at_k: float
    mean_reciprocal_rank: float
    found_at_rank_one: int
    false_refusals: int
    false_acceptances: int
    mean_best_score_answerable: float
    mean_best_score_unanswerable: float
    misses: list[str]
    threshold_sweep: list[ThresholdPoint]


def score_question(
    question_id: str,
    *,
    answerable: bool,
    expected_text: str | None,
    result: RetrievalResult,
    candidates: list[tuple[str, float]],
) -> QuestionOutcome:
    """Find where the expected passage landed among the retrieved candidates.

    A candidate counts as correct when it contains the labelled phrase. Matching on text rather
    than on identity is what lets the same labels survive a change of chunking strategy.
    """
    rank: int | None = None
    score: float | None = None

    if expected_text is not None:
        for position, (text, candidate_score) in enumerate(candidates, start=1):
            if expected_text in text:
                rank, score = position, candidate_score
                break

    return QuestionOutcome(
        question_id=question_id,
        answerable=answerable,
        rank_of_expected=rank,
        status=result.status,
        best_score=result.best_score or 0.0,
        score_of_expected=score,
    )


def build_report(
    label: str,
    outcomes: list[QuestionOutcome],
    chunk_count: int,
) -> EvaluationReport:
    answerable = [outcome for outcome in outcomes if outcome.answerable]
    unanswerable = [outcome for outcome in outcomes if not outcome.answerable]
    found = [outcome for outcome in answerable if outcome.found]

    return EvaluationReport(
        label=label,
        questions=len(outcomes),
        answerable=len(answerable),
        chunk_count=chunk_count,
        recall_at_k=_ratio(len(found), len(answerable)),
        mean_reciprocal_rank=_mean([outcome.reciprocal_rank for outcome in answerable]),
        found_at_rank_one=sum(1 for outcome in answerable if outcome.rank_of_expected == 1),
        false_refusals=sum(1 for outcome in outcomes if outcome.false_refusal),
        false_acceptances=sum(1 for outcome in outcomes if outcome.false_acceptance),
        mean_best_score_answerable=_mean([outcome.best_score for outcome in answerable]),
        mean_best_score_unanswerable=_mean([outcome.best_score for outcome in unanswerable]),
        misses=[outcome.question_id for outcome in answerable if not outcome.found],
        threshold_sweep=sweep_thresholds(outcomes),
    )


SWEEP_STEPS: tuple[float, ...] = tuple(round(0.05 * step, 2) for step in range(1, 17))


def sweep_thresholds(
    outcomes: list[QuestionOutcome],
    steps: tuple[float, ...] = SWEEP_STEPS,
) -> list[ThresholdPoint]:
    """Score every candidate floor against the same outcomes.

    A threshold cannot be chosen from one example, and this is what choosing it from a
    distribution looks like: the cost of each value is listed in both directions.
    """
    points: list[ThresholdPoint] = []

    for threshold in steps:
        refusals = sum(
            1
            for outcome in outcomes
            if outcome.answerable
            and (outcome.score_of_expected is None or outcome.score_of_expected < threshold)
        )
        acceptances = sum(
            1 for outcome in outcomes if not outcome.answerable and outcome.best_score >= threshold
        )
        points.append(
            ThresholdPoint(
                threshold=threshold,
                false_refusals=refusals,
                false_acceptances=acceptances,
            )
        )

    return points


def _ratio(part: int, whole: int) -> float:
    return round(part / whole, 4) if whole else 0.0


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


class AnswerReport(BaseModel):
    """End-to-end answering quality, measured after the model has had its say.

    The retrieval floor and the model are two independent chances to decline. Measuring them
    separately is what shows whether a permissive floor is safe: the question is not whether
    weak evidence reaches the model, but whether the model then answers from it anyway.
    """

    label: str
    answerable: int
    answered: int
    grounded: int
    refused_wrongly: int
    unanswerable: int
    correctly_declined: int
    answered_without_support: list[str]
    wrongly_refused: list[str]

    @property
    def groundedness(self) -> float:
        return round(self.grounded / self.answerable, 4) if self.answerable else 0.0

    @property
    def refusal_accuracy(self) -> float:
        return round(self.correctly_declined / self.unanswerable, 4) if self.unanswerable else 0.0
