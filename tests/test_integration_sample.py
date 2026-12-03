"""Integration tests on real PDF files in sample_documents/ (the synthetic sample ships
with the repo; drop your own real tender PDFs there too - they run automatically).

* Parts that need no model run everywhere.
* Real-embedding retrieval is skipped when the model can't be downloaded.
* The live Gemini test runs only if GEMINI_API_KEY is set (RUN_LIVE_TESTS=1).
"""
import os
from pathlib import Path

import pytest

from modules.document_service import ingest_pdf, run_analysis
from modules.embeddings import EmbeddingError, get_embedder
from modules.pdf_processor import process_pdf
from modules.rag_pipeline import RAGPipeline
from modules.text_chunker import chunk_document
from modules.vector_store import VectorStore

SAMPLES = sorted((Path(__file__).resolve().parent.parent / "sample_documents").glob("*.pdf"))
pytestmark = pytest.mark.skipif(not SAMPLES, reason="no PDFs in sample_documents/")


@pytest.fixture(params=SAMPLES, ids=lambda p: p.name)
def sample_bytes(request):
    return request.param.name, request.param.read_bytes()


def test_real_pdf_extracts_and_chunks_with_valid_pages(sample_bytes):
    name, data = sample_bytes
    doc = process_pdf(name, data)
    chunks = chunk_document(doc)
    assert doc.has_extractable_text and chunks
    assert all(1 <= c.page_number <= doc.num_pages for c in chunks)


def test_synthetic_sample_retrieval_hits_expected_pages(fake_embedder):
    path = next((p for p in SAMPLES if "synthetic" in p.name), None)
    if path is None:
        pytest.skip("synthetic sample not present")
    store = VectorStore()
    doc = ingest_pdf(path.name, path.read_bytes(), store, fake_embedder)
    # Ranking test: bypass the relevance threshold (tuned for the real model, not the fake).
    expected = {
        "earnest money deposit EMD amount": 4,
        "last date and time for submission of bids": 2,
        "minimum average annual turnover": 4,
        "equipment hot mix plants motor graders": 5,
    }
    for query, page in expected.items():
        top = store.search(fake_embedder.embed_query(query), [doc.doc_id], top_k=2, min_score=0.0)
        assert page in [r.chunk.page_number for r in top], query


@pytest.fixture(scope="module")
def real_embedder():
    try:
        return get_embedder()
    except EmbeddingError:
        pytest.skip("embedding model unavailable (offline)")


def test_real_embeddings_retrieval_on_samples(sample_bytes, real_embedder):
    name, data = sample_bytes
    store = VectorStore()
    doc = ingest_pdf(name, data, store, real_embedder)
    pipe = RAGPipeline(real_embedder, store, llm=None)
    assert pipe.retrieve("What is the earnest money deposit?", [doc.doc_id])
    # clearly unrelated query should fall below the relevance threshold
    assert pipe.retrieve("recipe for chocolate cake with butter", [doc.doc_id]) == []


@pytest.mark.skipif(
    not (os.getenv("RUN_LIVE_TESTS") == "1" and os.getenv("GEMINI_API_KEY")),
    reason="set RUN_LIVE_TESTS=1 and GEMINI_API_KEY to run live Gemini tests",
)
def test_live_gemini_end_to_end(real_embedder):
    from modules.llm_service import LLMService

    path = next((p for p in SAMPLES if "synthetic" in p.name), SAMPLES[0])
    store = VectorStore()
    doc = ingest_pdf(path.name, path.read_bytes(), store, real_embedder)
    llm = LLMService()
    ans = RAGPipeline(real_embedder, store, llm).answer("What is the EMD amount?", [doc.doc_id])
    assert ans.grounded and "96" in ans.answer
    assert 4 in [s.page_number for s in ans.sources]
    result = run_analysis(doc, store, real_embedder, llm)
    assert result.info.financial.emd_amount.found
    assert not result.info.financial.net_worth.value or result.info.financial.net_worth.page
