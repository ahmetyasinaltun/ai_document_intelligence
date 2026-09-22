# AI Document Intelligence

A document question-answering system: upload a PDF or text file, and get answers that are
grounded in that document, with references pointing back to the exact passages the answer
came from.

The interesting part is not the question-answering. It is that every answer can be traced to
a character range in the source document, and that the system says "insufficient evidence"
instead of inventing one when the document does not contain the answer.

> **Status: in progress.** Ingestion and chunking are implemented and tested. Embeddings,
> vector storage, retrieval, answer generation and evaluation are not built yet. See
> [PROGRESS.md](PROGRESS.md).

## Pipeline

```
upload -> extract text -> normalize -> chunk -> embed -> store vectors
                                                            |
question -> embed -> vector search -> build context -> LLM -> answer + sources
```

Each stage is a separate module with an explicit input and output. There is no single
`ask_ai()` function hiding the pipeline, because the point of the project is that every stage
can be inspected and measured on its own.

## Design decisions

### Embeddings run locally, generation runs on a hosted free tier

Embedding is the high-volume stage: ingesting one 50-page PDF produces a few hundred embedding
calls, while answering a question produces exactly one generation call. Hosted free tiers are
rate-limited per minute and per day, so the high-volume stage is the one that breaks first.

Embeddings therefore run locally with a small multilingual model, which means ingestion has no
quota, the test suite needs no network, and the deployed image depends on nothing external.
Generation calls a hosted free tier behind an adapter, so swapping providers touches one file.

### Chunking

Documents are split into overlapping chunks of roughly 400 estimated tokens with a 60-token
overlap, assembled from sentences.

- **400 tokens** because the target embedding model accepts 512 tokens per input. The headroom
  absorbs the model's required prefix and the error margin of the token estimate.
- **60 tokens of overlap**, about 15%, because a sentence that straddles a chunk boundary would
  otherwise be retrievable from neither side. More overlap inflates storage and lets a single
  passage occupy several top-k slots.
- **Sentences as the unit**, not paragraphs, because with paragraph-sized units the smallest
  piece that can be carried into the next chunk is a whole paragraph, which makes the overlap
  setting meaningless.
- Text with no sentence boundaries, such as an exported table, falls back to word boundaries
  and then to fixed-length cuts. Such a document produces valid chunks but no overlap, which is
  a documented limitation rather than a hidden one.

Token counts come from a deterministic estimator rather than a real tokenizer, so the test
suite stays fast and offline. It takes the larger of a word-based and a character-based
estimate: counting words alone collapses on text with little whitespace, where a single "word"
can be thousands of characters long.

### Citations point at stored text

Every chunk records `char_start` and `char_end` into the normalized document text, so
`document.text[chunk.char_start:chunk.char_end]` always reproduces the chunk exactly. A
citation is therefore a pointer into text the system stored, never something reconstructed
from the model's output. Page numbers are preserved for PDFs through a page map built during
extraction.

## Running it

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), Docker.

```bash
uv sync --all-groups          # install dependencies
cp .env.example .env          # adjust if needed
docker compose up -d          # PostgreSQL with pgvector on port 5432
uv run uvicorn app.main:app --reload
```

The API documentation is then at `http://localhost:8000/docs`.

## Development

```bash
uv run pytest                 # tests: no database, no network, no API keys required
uv run ruff check .           # lint
uv run ruff format .          # format
uv run mypy app               # type check
```

The same four commands run in CI on every push.

## Layout

```
app/
  config.py         centralized settings, the only place the environment is read
  main.py           FastAPI application factory
  ingestion/        upload -> normalized text with a page map
  chunking/         normalized text -> overlapping, page-aware chunks
tests/
  fixtures/         deterministic fixtures, including an in-memory PDF builder
```

## Limitations

- Scanned or image-only PDFs are rejected. OCR is out of scope.
- Only PDF and plain text are supported.
- Hyphenated words broken across PDF lines are not rejoined.
- The token estimator approximates the embedding model's tokenizer; it deliberately
  over-estimates rather than risking silent truncation.
