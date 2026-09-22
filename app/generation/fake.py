# Deterministic generation provider, so the pipeline can run with no API key and no network.

from __future__ import annotations

import json
import re

from app.generation.base import GenerationRequest, GenerationResult

_FIRST_EVIDENCE = re.compile(r'<evidence id="(\d+)"[^>]*>\n(.*?)\n</evidence>', re.DOTALL)


class FakeGenerator:
    """Echoes the first evidence passage and cites it.

    It answers nothing and understands nothing; it exists so every stage around generation can
    be tested and demonstrated without a key, a quota or a network call. The shape it returns
    is the same shape the real provider is held to, which is what makes it useful.
    """

    model = "fake"

    def generate(self, request: GenerationRequest) -> GenerationResult:
        match = _FIRST_EVIDENCE.search(request.user)

        if match is None:
            reply = {
                "sufficient": False,
                "answer": "No evidence was provided.",
                "used_sources": [],
            }
        else:
            passage = " ".join(match.group(2).split())
            reply = {
                "sufficient": True,
                "answer": f"According to the document: {passage}",
                "used_sources": [int(match.group(1))],
            }

        return GenerationResult(
            text=json.dumps(reply, ensure_ascii=False),
            model=self.model,
            input_tokens=len(request.user.split()),
            output_tokens=len(reply["answer"].split()) if isinstance(reply["answer"], str) else 0,
        )
