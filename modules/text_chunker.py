"""Text cleaning and page-aware chunking.

Public interface:
    - Chunk
    - clean_text(text) -> str
    - chunk_document(doc, chunk_size=None, chunk_overlap=None) -> list[Chunk]

Chunks never span pages, so every chunk maps to exactly one source page.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from config.settings import settings
from modules.pdf_processor import ProcessedDocument


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<doc_id[:8]>-p<page>-c<index>"
    doc_id: str
    filename: str
    page_number: int
    text: str


_WS = re.compile(r"[ \t\f\v ]+")
_MULTI_NL = re.compile(r"\n{3,}")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")


def clean_text(text: str) -> str:
    """Normalise whitespace and remove formatting noise without losing content."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)  # re-join words split across lines
    text = _WS.sub(" ", text)
    lines = [ln.strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split on paragraph/sentence/word boundaries with character overlap."""
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window = text[start:end]
            # Prefer paragraph, then line, then sentence, then space boundary,
            # but only if it keeps the chunk reasonably full (>50%).
            for sep in ("\n\n", "\n", ". ", " "):
                pos = window.rfind(sep)
                if pos > chunk_size * 0.5:
                    end = start + pos + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = end - overlap
        start = next_start if next_start > start else end  # guarantee progress
    return chunks


def chunk_document(
    doc: ProcessedDocument,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    chunk_size = settings.chunk_size if chunk_size is None else chunk_size
    chunk_overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    chunks: list[Chunk] = []
    for page in doc.pages:
        cleaned = clean_text(page.text)
        if not cleaned:
            continue
        for idx, piece in enumerate(_split_text(cleaned, chunk_size, chunk_overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id[:8]}-p{page.page_number}-c{idx}",
                    doc_id=doc.doc_id,
                    filename=doc.filename,
                    page_number=page.page_number,
                    text=piece,
                )
            )
    return chunks
