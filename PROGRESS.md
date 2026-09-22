# Progress

## Current Phase
Milestone 1 complete: repository skeleton, ingestion and chunking

## Status
Ingestion and chunking implemented and tested. Embeddings, storage, retrieval,
generation and evaluation not started.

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

## Current Task
Milestone 2: persistence and embeddings.

## Next
- SQLAlchemy models for documents and chunks, plus the first Alembic migration
- Embedding adapter interface with local, and fake implementations
- Upload endpoint with size/type validation and content-hash deduplication
- Background ingestion with document status transitions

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
`uv run pytest` 34 passed, `uv run ruff check .` clean, `uv run mypy app` clean.
Tests run with no database, no network and no provider credentials.

## Failure cases found during implementation
- A word-based token estimate counted a 4000-character unbroken run as one word, so a chunk
  far beyond the model limit passed validation. Fixed by taking the larger of a word-based
  and a character-based estimate.
- Chunk size was computed by summing segment counts, which ignored the separators between
  them and let chunks drift past the ceiling. Chunks are now measured as the exact text that
  will be stored.
- The overlap tail could exceed its budget and push the next chunk over the limit. The tail
  is now trimmed from the front until the chunk fits.

## Last Updated
2026-09-22 - milestone 1 complete
