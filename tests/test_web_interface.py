# Verifies the web interface is served and talks only to endpoints the API actually has.

from __future__ import annotations

import re

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def client() -> TestClient:
    return TestClient(create_app(Settings(environment="test")))


def test_the_interface_is_served_at_the_root() -> None:
    response = client().get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<title>AI Document Intelligence</title>" in response.text


def test_the_interface_is_not_part_of_the_api_schema() -> None:
    assert "/" not in client().get("/openapi.json").json()["paths"]


def test_every_endpoint_the_interface_calls_exists() -> None:
    # The page is plain HTML with no build step, so nothing else would catch a renamed route.
    app_client = client()
    page = app_client.get("/").text
    paths = set(app_client.get("/openapi.json").json()["paths"])

    templates = set(re.findall(r"[`\"](/documents[^`\"]*)[`\"]", page))
    called = set()
    for template in templates:
        template = re.sub(r"\$\{state\.documentId\}|\$\{id\}", "{document_id}", template)
        kinds = ("ask", "search") if "${kind}" in template else (None,)
        called |= {template.replace("${kind}", kind or "") for kind in kinds}

    assert called == {
        "/documents",
        "/documents/{document_id}",
        "/documents/{document_id}/text",
        "/documents/{document_id}/ask",
        "/documents/{document_id}/search",
    }
    assert called <= paths


def test_document_text_is_never_inserted_as_markup() -> None:
    # Uploaded text is untrusted. The page builds every node with textContent semantics.
    page = client().get("/").text

    assert "innerHTML" not in page
    assert "insertAdjacentHTML" not in page
