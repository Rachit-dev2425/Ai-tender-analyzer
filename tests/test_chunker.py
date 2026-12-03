import pytest

from modules.pdf_processor import PageText, ProcessedDocument
from modules.text_chunker import chunk_document, clean_text


def _doc(pages):
    return ProcessedDocument(
        doc_id="a" * 64,
        filename="t.pdf",
        num_pages=len(pages),
        pages=[PageText(i + 1, t) for i, t in enumerate(pages)],
    )


def test_clean_text_normalises_whitespace_and_hyphen_breaks():
    raw = "Hello   world\r\n\r\n\r\n\r\nturn-\nover   is  5 crore\x00"
    out = clean_text(raw)
    assert "  " not in out
    assert "\n\n\n" not in out
    assert "turnover" in out
    assert "\x00" not in out


def test_every_chunk_has_correct_page_and_metadata(sample_doc):
    chunks = chunk_document(sample_doc, chunk_size=80, chunk_overlap=10)
    assert chunks
    for c in chunks:
        assert c.doc_id == sample_doc.doc_id
        assert c.filename == "tender.pdf"
        page_text = sample_doc.pages[c.page_number - 1].text
        # words of the chunk must come from its own page
        first_word = c.text.split()[0]
        assert first_word in page_text


def test_chunks_respect_size_and_do_not_cross_pages():
    doc = _doc(["word " * 400, "other " * 400])
    chunks = chunk_document(doc, chunk_size=300, chunk_overlap=50)
    assert all(len(c.text) <= 300 for c in chunks)
    assert {c.page_number for c in chunks} == {1, 2}
    assert all(("other" in c.text) == (c.page_number == 2) for c in chunks)


def test_overlap_keeps_content_continuity():
    text = " ".join(f"w{i}" for i in range(300))
    chunks = chunk_document(_doc([text]), chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 2
    for a, b in zip(chunks, chunks[1:]):
        assert a.text.split()[-1] in b.text.split()[:15] or any(
            w in b.text for w in a.text.split()[-3:]
        )
    joined = " ".join(c.text for c in chunks)
    for i in range(300):
        assert f"w{i}" in joined  # nothing lost


def test_no_loss_of_key_facts_across_chunks(sample_doc):
    chunks = chunk_document(sample_doc, chunk_size=60, chunk_overlap=15)
    joined = " ".join(c.text for c in chunks)
    for fact in ("2,00,000", "30 June 2026", "audited"):
        assert fact in joined


def test_blank_pages_are_skipped():
    chunks = chunk_document(_doc(["", "Some real text here", "   "]))
    assert [c.page_number for c in chunks] == [2]


def test_invalid_config_rejected(sample_doc):
    with pytest.raises(ValueError):
        chunk_document(sample_doc, chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        chunk_document(sample_doc, chunk_size=0)


def test_chunk_ids_unique(sample_doc):
    chunks = chunk_document(sample_doc, chunk_size=50, chunk_overlap=5)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
