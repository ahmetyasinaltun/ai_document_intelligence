# Response shapes shared by more than one router.

from __future__ import annotations

from pydantic import BaseModel

from app.retrieval.models import RetrievalResult


class RetrievalMetadata(BaseModel):
    """Why a result looks the way it does.

    Returned during development so a weak answer can be traced to weak retrieval instead of
    being guessed at. It reports what was rejected, not only what was kept.
    """

    top_k: int
    min_relevance_score: float
    candidates_considered: int
    best_score: float | None

    @classmethod
    def from_result(cls, result: RetrievalResult) -> RetrievalMetadata:
        return cls(
            top_k=result.top_k,
            min_relevance_score=result.min_relevance_score,
            candidates_considered=result.candidates_considered,
            best_score=result.best_score,
        )
