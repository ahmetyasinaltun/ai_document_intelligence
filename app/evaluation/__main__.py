# Command line entry point: `uv run python -m app.evaluation`.

from __future__ import annotations

import argparse
from pathlib import Path

from app.chunking.chunker import ChunkingConfig
from app.config import Settings, get_settings
from app.embeddings.local import input_limit_for
from app.evaluation.dataset import DEFAULT_DATASET, load_dataset
from app.evaluation.metrics import EvaluationReport
from app.evaluation.runner import run_answer_evaluation, run_retrieval_evaluation


def render(report: EvaluationReport) -> None:
    print(f"\n{report.label}")
    print("-" * len(report.label))
    print(f"  chunks stored          {report.chunk_count}")
    print(f"  questions              {report.questions} ({report.answerable} answerable)")
    print(f"  recall@10              {report.recall_at_k:.3f}")
    print(f"  mean reciprocal rank   {report.mean_reciprocal_rank:.3f}")
    print(f"  correct at rank 1      {report.found_at_rank_one}/{report.answerable}")
    print(f"  false refusals         {report.false_refusals}")
    print(f"  false acceptances      {report.false_acceptances}")
    print(
        f"  mean best score        {report.mean_best_score_answerable:.3f} answerable, "
        f"{report.mean_best_score_unanswerable:.3f} unanswerable"
    )
    if report.misses:
        print(f"  not retrieved at all   {', '.join(report.misses)}")

    print("\n  relevance floor sweep")
    print("    threshold  false refusals  false acceptances")
    for point in report.threshold_sweep:
        print(f"    {point.threshold:<10.2f} {point.false_refusals:<15} {point.false_acceptances}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval on the labelled set.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--label", default="current configuration")
    parser.add_argument("--chunk-max-tokens", type=int, default=None)
    parser.add_argument("--chunk-overlap-tokens", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument(
        "--answers",
        action="store_true",
        help="also run the full pipeline through the model; spends free-tier quota",
    )
    parser.add_argument(
        "--ignore-sections",
        action="store_true",
        help="chunk without regard to document structure, to compare against it",
    )
    arguments = parser.parse_args()

    settings: Settings = get_settings()
    base = ChunkingConfig.from_settings(settings)
    chunking = ChunkingConfig(
        max_tokens=arguments.chunk_max_tokens or base.max_tokens,
        overlap_tokens=(
            base.overlap_tokens
            if arguments.chunk_overlap_tokens is None
            else arguments.chunk_overlap_tokens
        ),
        min_tokens=base.min_tokens,
        respect_sections=not arguments.ignore_sections,
    )

    # The same ceiling the application enforces at startup. Without this check the sweep can
    # measure configurations the system would refuse to run, and a chunk whose tail the model
    # never reads can still post a flattering score.
    limit = input_limit_for(settings.embedding_model)
    if chunking.max_tokens > int(limit * 0.85):
        raise SystemExit(
            f"chunk-max-tokens={chunking.max_tokens} exceeds the usable budget for "
            f"{settings.embedding_model}, which reads {limit} tokens. Measuring it would "
            "compare a configuration the application refuses to start with."
        )

    report = run_retrieval_evaluation(
        load_dataset(arguments.dataset),
        settings,
        label=arguments.label,
        chunking=chunking,
    )

    if arguments.json:
        print(report.model_dump_json(indent=2))
    else:
        render(report)

    if arguments.answers:
        answers = run_answer_evaluation(
            load_dataset(arguments.dataset), settings, label=arguments.label, chunking=chunking
        )
        print("\n  answering, through the model")
        print(
            f"    groundedness         {answers.groundedness:.3f} "
            f"({answers.grounded}/{answers.answerable} answered from the right passage)"
        )
        print(f"    wrongly refused      {answers.refused_wrongly} {answers.wrongly_refused}")
        print(
            f"    answered unsupported {len(answers.answered_without_support)} "
            f"{answers.answered_without_support}"
        )
        print(
            f"    refusal accuracy     {answers.refusal_accuracy:.3f} "
            f"({answers.correctly_declined}/{answers.unanswerable} correctly declined)"
        )


if __name__ == "__main__":
    main()
