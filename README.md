# Intelligent AI Tutor — RAG-Based Educational Assistant

A local, chapter-grounded AI Tutor built with **FastAPI**, **PyMuPDF**, **NumPy**, **Ollama** (`llama3.2:3b` + `nomic-embed-text`), and **LangGraph**.

## Demo Video

- [Watch Demo Video (Google Drive)](https://drive.google.com/file/d/1wePiDbO9CpehlVnJkouCHF9DxbQmIiej/view?usp=sharing)

## Architecture

```mermaid
flowchart LR
  UI["Frontend (HTML/CSS/JS)"] -->|POST /upload| API["FastAPI (app/main.py)"]
  API --> EXT["extract.py (PyMuPDF)"]
  EXT --> CHK["chunker.py (140w / 30w overlap)"]
  CHK --> EMB["llm.py (nomic-embed-text)"]
  EMB --> STR["store.py (NumPy .npy + JSON)"]
  UI -->|POST /chat| API
  API --> RAG["rag.py (Cosine Top-K + MIN_SIM=0.45)"]
  RAG --> LLM["llm.py (llama3.2:3b, temp=0.2)"]
  RAG --> IMG["images.py (0.6q + 0.4a + 0.03kw)"]
```

## Quickstart (macOS)

```bash
cd ai-tutor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Start Ollama and pull models
ollama serve
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# Run the server
uvicorn app.main:app --reload
```

## Running Tests

```bash
.venv/bin/python -m pytest -v
```

> **Note:** Unit and API tests use deterministic fake-model mode (`USE_FAKE_MODELS=true`) for plumbing verification. Real semantic quality evaluation requires a running Ollama server, the Sound chapter PDF, and the 6 diagram PNGs in `static/images/`.
