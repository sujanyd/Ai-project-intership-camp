"""Security and reliability tests: invalid files, size limits, path traversal, XSS."""

from pathlib import Path
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app


def test_invalid_extension_rejected():
    client = TestClient(app)
    res = client.post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert res.status_code == 400


def test_invalid_pdf_signature_rejected():
    client = TestClient(app)
    res = client.post("/upload", files={"file": ("fake.pdf", b"NOT_A_PDF", "application/pdf")})
    assert res.status_code == 400


def test_oversized_upload_returns_413(monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 0)
    client = TestClient(app)
    res = client.post("/upload", files={"file": ("big.pdf", b"%PDF-1.4\n...", "application/pdf")})
    assert res.status_code == 413


def test_path_traversal_in_images_endpoint():
    client = TestClient(app)
    res = client.get("/images/..%2F..%2Fetc")
    assert res.status_code == 404


def test_frontend_uses_textcontent_not_innerhtml_for_messages():
    js_path = Path(__file__).resolve().parent.parent / "static" / "app.js"
    content = js_path.read_text(encoding="utf-8")
    assert "p.textContent = text" in content
