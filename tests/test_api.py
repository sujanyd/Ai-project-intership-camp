"""API integration tests using FastAPI TestClient in fake-model mode."""

from pathlib import Path
import fitz
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app


def _make_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_health_endpoint(monkeypatch):
    monkeypatch.setattr(settings, "use_fake_models", True)
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_upload_and_chat_flow(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(settings, "use_fake_models", True)
    monkeypatch.setattr(settings, "topics_dir", tmp_path)
    monkeypatch.setattr(settings, "min_sim", 0.05)
    client = TestClient(app)

    pdf_bytes = _make_pdf_bytes("Sound is produced by vibrating objects such as a school bell.")
    up = client.post("/upload", files={"file": ("sound.pdf", pdf_bytes, "application/pdf")})
    assert up.status_code == 200
    topic_id = up.json()["topicId"]
    assert up.json()["pages"] == 1
    assert up.json()["chunks"] >= 1

    chat = client.post("/chat", json={"topicId": topic_id, "question": "How is sound produced?"})
    assert chat.status_code == 200
    body = chat.json()
    assert "answer" in body
    assert len(body["sources"]) >= 1


def test_unknown_topic_returns_404(monkeypatch):
    monkeypatch.setattr(settings, "use_fake_models", True)
    client = TestClient(app)
    res = client.post("/chat", json={"topicId": "nonexistent_topic_123", "question": "Hello?"})
    assert res.status_code == 404
