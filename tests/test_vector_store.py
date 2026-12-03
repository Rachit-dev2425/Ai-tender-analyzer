import numpy as np
import pytest

from modules.pdf_processor import PageText, ProcessedDocument
from modules.text_chunker import chunk_document
from modules.vector_store import VectorStore, VectorStoreError


def _doc(doc_id, name, pages):
    return ProcessedDocument(
        doc_id=doc_id, filename=name, num_pages=len(pages),
        pages=[PageText(i + 1, t) for i, t in enumerate(pages)],
    )


def _index(store, emb, doc):
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
    store.add_document(doc.doc_id, doc.filename, chunks, emb.embed_documents([c.text for c in chunks]))
    return chunks


def test_semantic_retrieval_returns_right_page(fake_embedder, sample_doc):
    store = VectorStore()
    _index(store, fake_embedder, sample_doc)
    res = store.search(fake_embedder.embed_query("What is the EMD amount?"), [sample_doc.doc_id], top_k=1)
    assert res[0].chunk.page_number == 2
    res = store.search(fake_embedder.embed_query("minimum annual turnover"), [sample_doc.doc_id], top_k=1)
    assert res[0].chunk.page_number == 1


def test_top_k_respected(fake_embedder, sample_doc):
    store = VectorStore()
    _index(store, fake_embedder, sample_doc)
    res = store.search(fake_embedder.embed_query("tender"), [sample_doc.doc_id], top_k=2)
    assert len(res) <= 2


def test_min_score_filters_irrelevant(fake_embedder, sample_doc):
    store = VectorStore()
    _index(store, fake_embedder, sample_doc)
    q = fake_embedder.embed_query("zebra giraffe astronomy")
    assert store.search(q, [sample_doc.doc_id], top_k=3, min_score=0.2) == []


def test_multiple_documents_do_not_mix(fake_embedder):
    d1 = _doc("1" * 64, "one.pdf", ["EMD is Rs 1 lakh for the road project."])
    d2 = _doc("2" * 64, "two.pdf", ["EMD is Rs 9 lakh for the bridge project."])
    store = VectorStore()
    _index(store, fake_embedder, d1)
    _index(store, fake_embedder, d2)
    q = fake_embedder.embed_query("EMD amount")
    only1 = store.search(q, [d1.doc_id], top_k=5)
    assert {r.chunk.doc_id for r in only1} == {d1.doc_id}
    assert all(r.chunk.filename == "one.pdf" and "1 lakh" in r.chunk.text for r in only1)
    both = store.search(q, [d1.doc_id, d2.doc_id], top_k=5)
    assert {r.chunk.doc_id for r in both} == {d1.doc_id, d2.doc_id}


def test_remove_document(fake_embedder, sample_doc):
    store = VectorStore()
    _index(store, fake_embedder, sample_doc)
    store.remove_document(sample_doc.doc_id)
    assert not store.has_document(sample_doc.doc_id)
    assert store.search(fake_embedder.embed_query("EMD"), [sample_doc.doc_id]) == []


def test_chunk_embedding_mismatch_rejected(fake_embedder, sample_doc):
    chunks = chunk_document(sample_doc, chunk_size=100, chunk_overlap=10)
    bad = fake_embedder.embed_documents([c.text for c in chunks][:-1])
    with pytest.raises(VectorStoreError):
        VectorStore().add_document("x", "x.pdf", chunks, bad)


def test_empty_chunks_rejected():
    with pytest.raises(VectorStoreError):
        VectorStore().add_document("x", "x.pdf", [], np.zeros((0, 4), dtype="float32"))


def test_dimension_mismatch_rejected(fake_embedder, sample_doc):
    store = VectorStore()
    _index(store, fake_embedder, sample_doc)
    with pytest.raises(VectorStoreError):
        store.search(np.ones((1, 8), dtype="float32"), [sample_doc.doc_id])
