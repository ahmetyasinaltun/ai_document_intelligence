# Runs the evaluation set through the real retrieval pipeline and reports the result.

from __future__ import annotations

from app.chunking.chunker import ChunkingConfig
from app.config import Settings
from app.embeddings.factory import build_embedding_provider
from app.evaluation.dataset import EvaluationSet
from app.evaluation.harness import ingest_all
from app.evaluation.metrics import (
    AnswerReport,
    EvaluationReport,
    QuestionOutcome,
    build_report,
    score_question,
)
from app.generation.factory import build_generation_provider
from app.generation.service import AnswerService, AnswerStatus
from app.retrieval.service import RetrievalService

# Candidates are examined beyond the configured top-k so recall and rank stay measurable even
# when the serving configuration would have cut the list short.
EVALUATION_TOP_K = 10


def run_retrieval_evaluation(
    dataset: EvaluationSet,
    settings: Settings,
    *,
    label: str,
    chunking: ChunkingConfig | None = None,
) -> EvaluationReport:
    """Ingest every document, ask every question, and score what came back."""
    embeddings = build_embedding_provider(settings)
    config = chunking or ChunkingConfig.from_settings(settings)

    index, identifiers = ingest_all(dataset.documents, embeddings, config)
    retrieval = RetrievalService(
        documents=index,
        chunks=index,
        embeddings=embeddings,
        top_k=EVALUATION_TOP_K,
        min_relevance_score=settings.min_relevance_score,
    )

    outcomes: list[QuestionOutcome] = []
    for question in dataset.questions:
        document_id = identifiers[question.document_id]
        result = retrieval.search(document_id, question.question)
        candidates = index.search(
            document_id,
            embeddings.embed_query(result.query),
            EVALUATION_TOP_K,
        )
        outcomes.append(
            score_question(
                question.id,
                answerable=question.answerable,
                expected_text=question.expected_text,
                result=result,
                candidates=[(candidate.text, candidate.score) for candidate in candidates],
            )
        )

    total_chunks = sum(len(chunks) for chunks in index.chunks.values())
    return build_report(label, outcomes, total_chunks)


def run_answer_evaluation(
    dataset: EvaluationSet,
    settings: Settings,
    *,
    label: str,
    chunking: ChunkingConfig | None = None,
) -> AnswerReport:
    """Ask every question through the full pipeline, including the model.

    This is the measurement that justifies a permissive relevance floor. Retrieval letting
    weak evidence through is only a problem if the model then answers from it, and that is
    exactly what this counts.
    """
    embeddings = build_embedding_provider(settings)
    config = chunking or ChunkingConfig.from_settings(settings)

    index, identifiers = ingest_all(dataset.documents, embeddings, config)
    service = AnswerService(
        retrieval=RetrievalService(
            documents=index,
            chunks=index,
            embeddings=embeddings,
            top_k=settings.retrieval_top_k,
            min_relevance_score=settings.min_relevance_score,
        ),
        generator=build_generation_provider(settings),
        max_output_tokens=settings.generation_max_output_tokens,
    )

    answered = grounded = refused_wrongly = correctly_declined = 0
    unsupported: list[str] = []
    wrongly_refused: list[str] = []

    for question in dataset.questions:
        answer = service.answer(identifiers[question.document_id], question.question)

        if question.answerable:
            if answer.status is AnswerStatus.ANSWERED:
                answered += 1
                supported = any(
                    question.expected_text
                    in index.texts[identifiers[question.document_id]][
                        source.char_start : source.char_end
                    ]
                    for source in answer.sources
                    if question.expected_text
                )
                if supported:
                    grounded += 1
                else:
                    unsupported.append(question.id)
            else:
                refused_wrongly += 1
                wrongly_refused.append(question.id)
        elif answer.status is not AnswerStatus.ANSWERED:
            correctly_declined += 1

    return AnswerReport(
        label=label,
        answerable=len(dataset.answerable),
        answered=answered,
        grounded=grounded,
        refused_wrongly=refused_wrongly,
        unanswerable=len(dataset.unanswerable),
        correctly_declined=correctly_declined,
        answered_without_support=unsupported,
        wrongly_refused=wrongly_refused,
    )
