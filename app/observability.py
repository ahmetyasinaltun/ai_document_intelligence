# Records how long each pipeline stage takes and how much work it did, without logging content.

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any

logger = logging.getLogger("pipeline")


@contextmanager
def stage(name: str, **context: Any) -> Iterator[dict[str, Any]]:
    """Time one pipeline stage and log the result.

    Measurements are logged, document text is not. Identifiers and counts are enough to
    explain what the pipeline did, while the content itself may be confidential.

    Values added to the yielded dictionary are logged alongside the duration, so a stage can
    report what it produced::

        with stage("chunk", document_id=str(document_id)) as measured:
            chunks = chunk_document(document)
            measured["chunk_count"] = len(chunks)
    """
    measured: dict[str, Any] = {}
    started = perf_counter()
    try:
        yield measured
    except Exception as error:
        duration_ms = (perf_counter() - started) * 1000
        logger.warning(
            "stage=%s status=failed duration_ms=%.1f error=%s %s",
            name,
            duration_ms,
            type(error).__name__,
            _format(context | measured),
        )
        raise

    duration_ms = (perf_counter() - started) * 1000
    logger.info(
        "stage=%s status=ok duration_ms=%.1f %s",
        name,
        duration_ms,
        _format(context | measured),
    )


def _format(fields: dict[str, Any]) -> str:
    return " ".join(f"{key}={value}" for key, value in sorted(fields.items()))
