# Progress

## Current Phase
MVP complete and measured. Next work is optional enhancement.

## Status
Every stage runs end to end against the real providers: upload, extraction,
chunking, embedding, pgvector storage, retrieval, grounded answers with
sources, and a labelled evaluation set that settled two design decisions.

## What works
- **Ingestion** — PDF and plain text, normalized once so offsets stay stable, page map for
  PDFs, content-hash deduplication, background processing with an explicit status.
- **Chunking** — cut at the document's own headings first, then packed to a token budget with
  overlap, assembled from sentences. Every chunk resolves back to its exact character range.
- **Embeddings** — local multilingual model, no quota and no network at test time. Passage and
  query methods are separate because retrieval models are asymmetric.
- **Storage** — PostgreSQL with pgvector, HNSW cosine index, Alembic migrations.
- **Retrieval** — vector search scoped to one document, configurable top-k, relevance floor
  applied in the service, three explicit outcomes, metadata on every response.
- **Generation** — Gemini behind a four-model fallback chain, structured output, citations
  mapped back to retrieved passages, refusal when the evidence does not support an answer.
- **Web interface** — one static page at `/`: upload, ask or search, and every cited passage
  marked in the document text by its stored character range.
- **Evaluation** — 3 documents, 27 questions, retrieval metrics plus an end-to-end answering
  pass.

## How to verify
```bash
docker compose up -d                 # PostgreSQL with pgvector on host port 5433
uv run alembic upgrade head
uv run pytest                        # 189 passed, no database or network needed
uv run pytest -m integration         # 10 passed against live pgvector
uv run pytest -m model               # 8 passed, downloads the embedding model
uv run pytest -m llm                 # 5 passed, spends free-tier quota
uv run ruff check . && uv run ruff format --check . && uv run mypy app
uv run python -m app.evaluation --answers
```

Expected evaluation numbers: recall@10 1.000, MRR 0.949, top chunk correct 21/23,
groundedness 0.913, unanswerable declined 4/4, answers from unsupported passages 0.

## Decisions
- **Free tier only.** Embeddings run locally because that is the high-volume stage; generation
  uses a hosted free tier behind an adapter.
- **Turkish and English documents**, so the embedding model must be multilingual.
- **SQLAlchemy 2.0 with Alembic**, synchronous, modular monolith, a provider adapter wherever
  an external service is involved.
- **Chunk size is bound to the embedding model's input limit** and validated at startup.
  Changing the model's vector width is a migration, not an environment variable.
- **Chunk boundaries follow document structure.** Adopted on measurement: MRR 0.804 to 0.949.
- **The relevance floor is low (0.25) on purpose.** No threshold separates answerable from
  unanswerable questions, so the model is the decisive defence. Measured: 4 of 4 correctly
  declined, and no answer from an unsupported passage.
- **The web interface is one static page served by the API**, with no build step. It uses only
  the public endpoints, and marks citations by their stored character ranges.

## Open items, in the order I would take them
1. **Hybrid search, BM25 fused with vector scores.** Aimed squarely at the two recorded
   failures, where question and passage share almost no vocabulary. Postgres ships a Turkish
   text search configuration, so this is a `tsvector` column, a GIN index, one migration and a
   fusion step. Measure against the same set before keeping it.
2. **Query rewriting.** Cheaper to try than hybrid search and may cover the same failures, so
   worth measuring first.
3. **Reranking.** Only if the numbers show the right chunk is retrieved but mis-ranked. That
   is not the current problem: recall@10 is already 1.000.
4. **Grow the evaluation set.** 27 questions settled two decisions but cannot resolve a
   difference of a point or two. The three documents also produce only 16 chunks, so
   recall@10 is close to guaranteed; longer documents are needed before that number says
   anything.

## Recorded failure cases
- Two questions are refused although the document answers them, both because the wording
  shares almost no vocabulary with the passage: *"Fişini kaybettiğim harcamayı geri alabilir
  miyim?"* against *"Belgesiz masraflar iade edilmez"*, and *"Bir yıl önceki yedeğime
  ulaşabilir miyim?"* against *"Doksan günü aşan yedekler otomatik olarak silinir"*. Both are
  ranked correctly and land just under the floor. Lowering the floor further would admit the
  unanswerable questions too, which is the argument for item 1 above.
- Heading detection is a heuristic over line shape, because extracted text keeps no
  formatting. A document whose sections are not introduced by short lines gets no benefit.

## Problems found and fixed, worth not rediscovering
- The embedding model reads **128 tokens and silently discards the rest**, while chunks were
  configured at 400. Proof: appending a sentence to a 330-word passage left the vector
  identical, cosine 1.000000. Chunk size is now bound to the model limit.
- Chunk size was computed by summing segments, which ignored the separators between them. A
  candidate chunk is now measured as the exact text that will be stored.
- The overlap tail could exceed its budget and push the next chunk over the ceiling.
- A word-only token estimate counted a 4000-character unbroken run as one word. The estimator
  now takes the larger of a word-based and a character-based count.
- The generated Alembic migration referenced `pgvector` without importing it and never created
  the extension, so a clean database could not be migrated.
- The evaluation command bypassed the startup validation and measured chunk sizes above the
  model limit. **Those configurations scored better**, which is how a measurement artifact
  convinces you. It now enforces the same ceiling.
- The first heading heuristic found nothing: it assumed a heading was its own paragraph, while
  in these documents the heading is the first line of the same block.
- The relevance floor was briefly raised to 0.55 from a five-sentence sample, and then rejected
  a correct chunk scoring 0.531. Anecdotes are not calibration.

## Environment notes
- A PostgreSQL service already listens on **5432** on this machine, so the container publishes
  **5433**. The application and the compose file agree on that.
- `gemini-2.5-flash` returns **404** for this key: withdrawn for new users. The model list and
  the set of callable models are not the same thing.
- `gemini-3.8-flash` returns 503 often. The fallback chain covers it; a single-model setup
  would look like an outage.
- The embedding model caches into `.model_cache/` inside the project, not the system temp
  directory, which Windows clears.
- `.env` holds a working `APP_GEMINI_API_KEY` and is git-ignored. `.env.example` documents
  every setting.

## Verification at last commit
`uv run pytest` 189 passed; `-m integration` 10 passed; `-m model` 8 passed; `-m llm` 5 passed
including the prompt-injection case; ruff, ruff format and mypy clean; `alembic downgrade base`
followed by `upgrade head` applies cleanly.

## Last Updated
2026-09-22 - MVP complete, reviewed and handed off
