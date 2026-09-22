# Progress

## Current Phase
Milestone 4 complete: grounded answer generation

## Status
The MVP pipeline runs end to end against the real model, the real database and
the real hosted LLM. Evaluation is the remaining MVP requirement.

## Completed
- Core RAG/document-intelligence goal defined
- MVP and evaluation requirements defined
- Security and prompt-injection rules defined
- Environment verified: Python 3.12.10 (`py -3.12`), Docker 29.5.2 running, Node 24.11.1
- Blocking decisions resolved with the user (see Decisions)
- Repository bootstrapped: git, uv project, ruff/mypy/pytest config, GitHub Actions CI, `README.md`
- Docker Compose with pgvector verified locally (extension version 0.8.6)
- Ingestion: format resolution, text normalization, plain-text decoding (utf-8 / cp1254), PDF extraction with a page map
- Chunking: sentence-based segmentation, token-budgeted grouping with overlap, exact source offsets, page attribution
- 34 tests passing; ruff, ruff format and mypy clean
- Schema: documents and chunks tables, pgvector column, HNSW cosine index, first Alembic migration applied
- Embeddings: provider protocol with asymmetric passage/query methods, local model adapter (lazy optional dependency), deterministic hashing provider, dimension guard against the schema
- Repository boundary: protocol consumed by ingestion, SQL implementation, in-memory fake for offline tests
- Ingestion service: content-hash deduplication, status lifecycle, batched embedding, failures recorded rather than raised
- API: POST /documents with size and type validation and filename sanitization, GET /documents/{id}, background processing
- Observability: per-stage duration and counts logged, never document text
- CI now runs a pgvector service and applies migrations
- Local embedding model installed and verified end to end: upload through the API, real
  vectors, real pgvector search, Turkish and English questions
- Chunk size is now derived from the embedding model's input limit and checked at startup
- Prefix strategy chosen by model family, since e5 wants markers and MiniLM does not
- Retrieval: vector search scoped to one document, configurable top-k, relevance floor applied
  in the service so rejected candidates stay visible
- Three explicit outcomes: evidence found, low relevance, no matches
- Source references in the shape the citation contract fixed, snippets included
- Retrieval metadata returned on every search: candidates considered, best score, floor
- POST /documents/{id}/search, with 404 for unknown, 409 for not-yet-searchable, 422 for a
  blank or overlong question
- Generation: provider boundary with errors classified by whether another model could help
- Gemini adapter over REST with structured output, so response shape is validated not hoped for
- Fallback chain across four models, advancing only on recoverable failures
- Prompt keeps document text inside numbered evidence blocks and neutralizes block breakout
- No model call at all when retrieval finds no evidence
- Citations mapped back to retrieved passages; invented ids discarded, uncited answers refused
- POST /documents/{id}/ask, with 503 when every model in the chain is unavailable

## Current Task
Milestone 5: evaluation, then the chunking decision it unblocks.

## Next
- Evaluation set: realistic questions with the section that answers each, plus hard cases
- Retrieval metrics: recall@k, MRR, and the false refusal and false acceptance rates
- Calibrate the relevance floor from that distribution instead of from anecdotes
- Try structure-aware chunking and keep it only if the numbers improve

## Blockers
None.

## Decisions

### Confirmed with the user
- **Cost model: free-tier only.** No paid API usage anywhere in the project.
- **Document languages: Turkish + English.** A multilingual embedding model is mandatory.
- **Scope: backend-only for the MVP.** UI decision deferred until after MVP verification.

### Provider split (rationale: call volume)
- **Embeddings run locally** (`multilingual-e5-small`, 384 dims, CPU/ONNX).
  Embedding is the high-volume stage (one call per chunk), which is exactly what free
  hosted tiers rate-limit first. Local means no quota, offline tests, deterministic
  vectors, and a deployable Docker image (~1GB RAM).
- **Generation uses a hosted free tier** (Gemini by default, swappable for Groq/OpenRouter).
  One call per question; volume fits a free tier comfortably, and answer quality matters
  more here than it does for embeddings.
- **Three adapters per provider boundary:** local, hosted, and fake (tests never hit a network).

### Technical choices (agent-selected, non-blocking)
- SQLAlchemy 2.0 + Alembic (not SQLModel — keeps DB models separate from API schemas)
- Synchronous engine; async is not justified at this scale
- `pypdf` for PDF text extraction; scanned/image-only PDFs are rejected with an explicit error (OCR is out of scope)
- Formats: PDF + plain text only
- Token-based chunking with page-number tracking for citations
- Ingestion runs via FastAPI BackgroundTasks with a `status` field on the document (no Celery)
- Tooling: uv, ruff, pytest, mypy
- Deployment target: Docker image + Neon/Supabase (free pgvector)

## Verification
`uv run pytest` 166 passed (10 against a live pgvector), `uv run pytest -m model` 8 passed
against the real embedding model, `uv run pytest -m llm` 5 passed against the hosted model
including the prompt-injection case, `uv run ruff check .` clean,
`uv run ruff format --check .` clean, `uv run mypy app` clean.
Unit tests run with no database, no network and no provider credentials; integration tests
skip themselves when no database is reachable.

## Failure cases found during implementation
- A word-based token estimate counted a 4000-character unbroken run as one word, so a chunk
  far beyond the model limit passed validation. Fixed by taking the larger of a word-based
  and a character-based estimate.
- Chunk size was computed by summing segment counts, which ignored the separators between
  them and let chunks drift past the ceiling. Chunks are now measured as the exact text that
  will be stored.
- The overlap tail could exceed its budget and push the next chunk over the limit. The tail
  is now trimmed from the front until the chunk fits.
- Local PostgreSQL was already bound to host port 5432, so the container was reachable through
  `docker compose exec` but not from the application. The project now uses host port 5433.
- The generated Alembic migration referenced `pgvector` without importing it and did not
  create the extension, so a clean database could not be migrated.
- The chosen embedding model reads only 128 tokens and discards the rest without any error,
  while chunks were configured at 400. Appending a sentence to a 330-word passage changed its
  vector by nothing at all: cosine 1.000000. Every long chunk had an invisible tail. Chunk
  size is now bound to the model limit and validated at startup.
- The relevance floor was first raised to 0.55 from a five-sentence sample, which then
  rejected a correct chunk scoring 0.531. Anecdotes are not calibration, so the floor is back
  to a permissive 0.35 until the evaluation set exists.
- `intfloat/multilingual-e5-small` is not available in fastembed, so the default model is
  `paraphrase-multilingual-MiniLM-L12-v2`. It is symmetric, so the e5 prefixes had to become
  model-dependent instead of unconditional.
- `gemini-2.5-flash` returns 404 for this key: withdrawn for new users. The model list and
  the set of callable models are not the same thing.
- `gemini-3.8-flash` returned 503 repeatedly during verification while `gemini-3.6-flash`
  served the same requests. The fallback chain turned what would have been an outage into a
  slower answer.
- An unhealthy model in the chain burned the full 60 second timeout before the next was tried,
  so the timeout is now 30 seconds.
- A question whose answer was in the document was refused: the passage shared a chunk with
  injected instruction text, which diluted the chunk enough to fall under the floor. A false
  refusal, and evidence that chunk composition and the floor cannot be calibrated separately.
- Open, for the evaluation milestone: chunks can span two sections. Asked about expense
  reimbursement, the system ranked the chunk containing that section third, behind two that do
  not cover it, because it shares a chunk with two unrelated sections. Not fixed yet on
  purpose: changing chunking strategy on one anecdote is the same mistake as calibrating a
  threshold on one.

## Last Updated
2026-09-22 - milestone 4 complete, MVP pipeline verified against the real providers
