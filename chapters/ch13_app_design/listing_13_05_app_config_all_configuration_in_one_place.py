"""Listing 13.5: `app/config.py`: all configuration in one place"""
"""Application settings, read once from the .env file."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def env(name: str, default: str) -> str:
    """Return an environment variable, or a default."""
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    base_url: str = env("BASE_URL", "http://localhost:11434/v1")
    api_key: str = env("API_KEY", "ollama")
    model: str = env("MODEL", "qwen3:1.7b")
    temperature: float = float(env("TEMPERATURE", "0.1"))
    embedding_provider: str = env("EMBEDDING_PROVIDER",
                                  "huggingface")
    embedding_model: str = env(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2")
    data_dir: Path = Path(env("DATA_DIR", "data"))
    chunk_size: int = int(env("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(env("CHUNK_OVERLAP", "200"))
    top_k: int = int(env("TOP_K", "4"))
    api_url: str = env("API_URL", "http://localhost:8000")

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"


settings = Settings()
