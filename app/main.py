"""FastAPI backend for the Intelligent AI Tutor."""

from __future__ import annotations

import os
import re
import tempfile
import uuid
from pathlib import Path

import anyio
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.chunker import chunk_pages
from app.config import settings
from app.exceptions import (
    ExtractionError,
    FileTooLargeError,
    InvalidFileError,
    ModelUnavailableError,
    StoreCorruptionError,
    TopicNotFoundError,
)
from app.extract import extract_pdf_pages
from app.images import load_images_metadata, select_image
from app.llm import check_ollama_health, embed
from app.rag import answer_question
from app.schemas import ChatDebug, ChatRequest, ChatResponse, HealthResponse, UploadResponse
from app.store import compute_file_hash, save_topic, validate_topic_id

app = FastAPI(title="Intelligent AI Tutor", version="1.0.0")

if settings.static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")


def _slugify_topic(filename: str) -> str:
    stem = Path(filename).stem.lower()
    slug = re.sub(r"[^a-z0-9_-]+", "_", stem).strip("_")[:32] or "chapter"
    return f"{slug}_{uuid.uuid4().hex[:6]}"


@app.get("/")
async def serve_index() -> FileResponse:
    index_path = settings.static_dir / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(index_path)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    info = await anyio.to_thread.run_sync(check_ollama_health)
    return HealthResponse(**info)


@app.get("/images/{topic_id}")
async def get_topic_images(topic_id: str) -> dict:
    try:
        validate_topic_id(topic_id)
    except TopicNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    all_images = load_images_metadata()
    matched = [
        img
        for img in all_images
        if img.get("topic") == topic_id or topic_id.lower().startswith(str(img.get("topic", "")).lower())
    ]
    return {"topicId": topic_id, "images": matched}


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    fd, tmp_path_str = tempfile.mkstemp(suffix=".pdf")
    tmp_path = Path(tmp_path_str)

    try:
        total_read = 0
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = await file.read(1024 * 256)
                if not chunk:
                    break
                total_read += len(chunk)
                if total_read > max_bytes:
                    raise FileTooLargeError(f"File exceeds {settings.max_upload_mb} MB limit.")
                out.write(chunk)

        if total_read < 5 or tmp_path.read_bytes()[:5] != b"%PDF-":
            raise InvalidFileError("Invalid PDF signature.")

        def _process() -> UploadResponse:
            pages = extract_pdf_pages(tmp_path)
            chunks = chunk_pages(pages)
            if not chunks:
                raise ExtractionError("No usable text chunks could be created from this PDF.")
            vectors = embed([c["text"] for c in chunks], prefix="search_document:")
            doc_hash = compute_file_hash(tmp_path)
            topic_id = _slugify_topic(file.filename or "chapter.pdf")
            save_topic(topic_id, chunks, vectors, doc_hash, len(pages))
            return UploadResponse(topicId=topic_id, pages=len(pages), chunks=len(chunks))

        return await anyio.to_thread.run_sync(_process)

    except FileTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except InvalidFileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    try:
        def _run_chat() -> ChatResponse:
            rag_res = answer_question(req.topicId, req.question)
            img = select_image(
                question=req.question,
                answer=rag_res["answer"],
                topic_id=req.topicId,
                refused=rag_res["refused"],
            )
            return ChatResponse(
                answer=rag_res["answer"],
                image=img,
                sources=rag_res["sources"],
                debug=ChatDebug(
                    top_score=rag_res["top_score"],
                    refused=rag_res["refused"],
                    model_mode="fake" if settings.use_fake_models else "ollama",
                ),
            )

        return await anyio.to_thread.run_sync(_run_chat)
    except TopicNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except StoreCorruptionError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
