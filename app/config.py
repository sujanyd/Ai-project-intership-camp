"""Application configuration loaded from environment variables."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for the AI Tutor application."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    base_dir: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = base_dir / "data"
    topics_dir: Path = data_dir / "topics"
    images_metadata_path: Path = data_dir / "images.json"
    static_dir: Path = base_dir / "static"

    # Ollama
    ollama_base_url: str = "http://127.0.0.1:11434"
    llm_model: str = "llama3.2:3b"
    embed_model: str = "nomic-embed-text"
    llm_temperature: float = 0.2
    llm_num_ctx: int = 4096
    ollama_timeout_seconds: float = 60.0

    # Chunking
    chunk_target_words: int = 140
    chunk_overlap_words: int = 30
    chunk_min_words: int = 15

    # Retrieval & Image Scoring
    top_k: int = 4
    min_sim: float = 0.45
    img_min_sim: float = 0.50

    # Security & Upload Limits
    max_upload_mb: int = 25
    max_pdf_pages: int = 200

    # Testing / Plumbing Mode
    use_fake_models: bool = False


settings = Settings()
