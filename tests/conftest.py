"""Shared fixtures: PDFs are generated in-memory so tests need no external files."""
import sys
from pathlib import Path

import pymupdf as fitz
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def make_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(fitz.Rect(50, 50, 550, 780), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    return make_pdf(
        [
            "TENDER NOTICE No. ABC/2026/01. Issuing organization: Test Authority. "
            "Minimum annual turnover Rs. 5 crore.",
            "EMD amount is Rs. 2,00,000. Submission deadline 30 June 2026 at 3 PM.",
            "Required documents: registration certificate, audited financial statements.",
        ]
    )


@pytest.fixture
def scanned_like_pdf_bytes() -> bytes:
    return make_pdf(["", "", ""])  # blank pages, no text layer


@pytest.fixture
def encrypted_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret tender text that is long enough to count.")
    data = doc.tobytes(
        encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="user"
    )
    doc.close()
    return data


# ---------------------------------------------------------------------------
# Fake embedder (hashed bag-of-words) so retrieval logic can be tested offline.
# ---------------------------------------------------------------------------
import re as _re
import zlib as _zlib

import numpy as _np


class FakeEmbedder:
    dimension = 256

    def _vec(self, text: str):
        v = _np.zeros(self.dimension, dtype="float32")
        for tok in _re.findall(r"[a-z0-9]+", text.lower()):
            v[_zlib.crc32(tok.encode()) % self.dimension] += 1.0
        n = _np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts, batch_size=32):
        if not texts:
            return _np.zeros((0, self.dimension), dtype="float32")
        return _np.vstack([self._vec(t) for t in texts]).astype("float32")

    def embed_query(self, text):
        if not text or not text.strip():
            from modules.embeddings import EmbeddingError

            raise EmbeddingError("Cannot embed an empty question.")
        return self.embed_documents([text])


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def sample_doc(sample_pdf_bytes):
    from modules.pdf_processor import process_pdf

    return process_pdf("tender.pdf", sample_pdf_bytes)


class FakeLLM:
    """Records prompts; returns scripted output (string or callable)."""

    def __init__(self, response="Answer [S1]"):
        self.response = response
        self.calls = []

    def generate(self, prompt, system_instruction=None, json_mode=False, temperature=0.1):
        self.calls.append(
            {"prompt": prompt, "system": system_instruction, "json_mode": json_mode}
        )
        return self.response(prompt) if callable(self.response) else self.response


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def indexed_store(fake_embedder, sample_doc):
    from modules.text_chunker import chunk_document
    from modules.vector_store import VectorStore

    store = VectorStore()
    chunks = chunk_document(sample_doc, chunk_size=200, chunk_overlap=20)
    store.add_document(
        sample_doc.doc_id, sample_doc.filename, chunks,
        fake_embedder.embed_documents([c.text for c in chunks]),
    )
    return store
