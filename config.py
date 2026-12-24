"""Central configuration for the Policy Compliance Assessment System.

Loads environment variables from a local .env file (if present) without
hardcoding any API keys or secrets.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

# Load .env once at module import without overriding already-set env vars
load_dotenv(override=False)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
METADATA_FILE = FAISS_INDEX_DIR / "index_manifest.json"


DEFAULT_GEMINI_MODELS: List[str] = [
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
]

DEFAULT_EMBEDDING_MODELS: List[str] = [
    "models/gemini-embedding-001",
    "gemini-embedding-001",
]


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration."""

    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
        ).strip()
    )
    chunk_size: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_SIZE", "900"))
    )
    chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "150"))
    )
    top_k: int = field(
        default_factory=lambda: int(os.getenv("TOP_K_RESULTS", "5"))
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("GEMINI_TEMPERATURE", "0.1"))
    )
    max_file_size_mb: int = field(
        default_factory=lambda: int(os.getenv("MAX_PDF_SIZE_MB", "25"))
    )
    faiss_dir: Path = FAISS_INDEX_DIR
    manifest_path: Path = METADATA_FILE

    @staticmethod
    def get_env_api_key() -> str:
        """Return API key from standard environment variables, or empty string."""
        return (
            os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or ""
        ).strip()


def load_config() -> AppConfig:
    """Construct a validated AppConfig instance."""
    return AppConfig()
