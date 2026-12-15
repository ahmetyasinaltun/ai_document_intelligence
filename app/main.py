# FastAPI application entry point: wires routers, the web interface and a health check.

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.api.ask import router as ask_router
from app.api.documents import router as documents_router
from app.api.search import router as search_router
from app.config import Settings, get_settings
from app.embeddings.factory import validate_chunking_fits_model

# A single static page with no build step: the interface is a client of the same public API.
WEB_INTERFACE = Path(__file__).parent / "web" / "index.html"


class HealthResponse(BaseModel):
    status: str
    environment: str


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory, so tests can build an app with their own settings."""
    resolved = settings or get_settings()
    validate_chunking_fits_model(resolved)

    app = FastAPI(
        title="AI Document Intelligence",
        description=(
            "Upload a document, retrieve relevant passages, and answer questions "
            "with references back to the source text."
        ),
        version="0.1.0",
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok", environment=resolved.environment)

    @app.get("/", include_in_schema=False)
    def web_interface() -> FileResponse:
        return FileResponse(WEB_INTERFACE, media_type="text/html")

    app.include_router(documents_router)
    app.include_router(search_router)
    app.include_router(ask_router)

    return app


app = create_app()
