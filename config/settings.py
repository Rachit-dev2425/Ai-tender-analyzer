"""Central configuration. All values come from environment variables (.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    gemini_model: str
    gemini_fallback_model: str
    embedding_model: str
    max_upload_mb: int
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_relevance_score: float
    llm_timeout_s: int
    # A page with fewer extracted characters than this is treated as "no text".
    min_chars_per_page: int = 25
    # If less than this fraction of pages have text, the PDF is treated as scanned.
    min_text_page_ratio: float = 0.2

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def get_settings() -> Settings:
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        gemini_fallback_model=os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite").strip(),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        max_upload_mb=_int("MAX_UPLOAD_MB", 25),
        chunk_size=_int("CHUNK_SIZE", 1000),
        chunk_overlap=_int("CHUNK_OVERLAP", 150),
        top_k=_int("TOP_K", 5),
        min_relevance_score=_float("MIN_RELEVANCE_SCORE", 0.2),
        llm_timeout_s=_int("LLM_TIMEOUT_S", 60),
    )


settings = get_settings()
