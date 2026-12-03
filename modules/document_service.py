"""Glue between the modules: ingest a PDF (extract -> chunk -> embed -> index) and
run the automatic analysis (structured extraction + summary).

Public interface:
    - ingest_pdf(filename, data, store, embedder, progress=None) -> ProcessedDocument
    - Analysis(info, summary, summary_error)
    - run_analysis(doc, store, embedder, llm, progress=None) -> Analysis
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from modules.llm_service import LLMError
from modules.pdf_processor import ProcessedDocument, process_pdf
from modules.summarizer import generate_summary
from modules.tender_extractor import TenderInfo, extract_tender_info
from modules.text_chunker import chunk_document
from modules.vector_store import VectorStore, VectorStoreError

Progress = Callable[[str, float], None]


def _p(progress: Progress | None, msg: str, frac: float) -> None:
    if progress:
        progress(msg, frac)


def ingest_pdf(filename, data, store: VectorStore, embedder, progress: Progress | None = None) -> ProcessedDocument:
    _p(progress, "Extracting text from PDF...", 0.1)
    doc = process_pdf(filename, data)
    if store.has_document(doc.doc_id):  # unchanged document: never re-embed
        _p(progress, "Already indexed.", 1.0)
        return doc
    _p(progress, "Splitting text into chunks...", 0.35)
    chunks = chunk_document(doc)
    if not chunks:
        raise VectorStoreError("No text chunks could be created from this document.")
    _p(progress, f"Generating embeddings for {len(chunks)} chunks...", 0.55)
    vectors = embedder.embed_documents([c.text for c in chunks])
    _p(progress, "Building search index...", 0.9)
    store.add_document(doc.doc_id, doc.filename, chunks, vectors)
    _p(progress, "Document ready.", 1.0)
    return doc


@dataclass
class Analysis:
    info: TenderInfo
    summary: str | None = None
    summary_error: str | None = None


def run_analysis(doc: ProcessedDocument, store, embedder, llm, progress: Progress | None = None) -> Analysis:
    _p(progress, "Extracting structured tender information...", 0.1)
    info = extract_tender_info(doc.doc_id, store, embedder, llm, doc.num_pages)
    _p(progress, "Generating tender summary...", 0.75)
    analysis = Analysis(info=info)
    try:
        analysis.summary = generate_summary(doc.doc_id, store, embedder, llm, info)
    except (LLMError, ValueError) as exc:
        analysis.summary_error = str(exc)
    _p(progress, "Analysis complete.", 1.0)
    return analysis
