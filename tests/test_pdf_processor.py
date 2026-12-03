import pytest

from modules.pdf_processor import PDFProcessingError, process_pdf, validate_upload


def test_extracts_text_and_page_count(sample_pdf_bytes):
    doc = process_pdf("tender.pdf", sample_pdf_bytes)
    assert doc.num_pages == 3
    assert doc.has_extractable_text
    assert doc.filename == "tender.pdf"
    assert len(doc.doc_id) == 64


def test_page_numbers_preserved_and_content_matches_page(sample_pdf_bytes):
    doc = process_pdf("tender.pdf", sample_pdf_bytes)
    assert [p.page_number for p in doc.pages] == [1, 2, 3]
    assert "turnover" in doc.pages[0].text
    assert "EMD" in doc.pages[1].text
    assert "Required documents" in doc.pages[2].text
    assert "EMD" not in doc.pages[0].text


def test_same_bytes_give_same_doc_id(sample_pdf_bytes):
    a = process_pdf("a.pdf", sample_pdf_bytes)
    b = process_pdf("b.pdf", sample_pdf_bytes)
    assert a.doc_id == b.doc_id


def test_rejects_non_pdf_extension(sample_pdf_bytes):
    with pytest.raises(PDFProcessingError, match="Unsupported file type"):
        process_pdf("tender.docx", sample_pdf_bytes)


def test_rejects_empty_file():
    with pytest.raises(PDFProcessingError, match="empty"):
        process_pdf("tender.pdf", b"")


def test_rejects_oversized_file(sample_pdf_bytes):
    with pytest.raises(PDFProcessingError, match="too large"):
        validate_upload("tender.pdf", sample_pdf_bytes, max_bytes=100)


def test_rejects_fake_pdf():
    with pytest.raises(PDFProcessingError, match="valid PDF"):
        process_pdf("tender.pdf", b"this is plain text, not a pdf" * 10)


def test_rejects_corrupted_pdf(sample_pdf_bytes):
    corrupted = sample_pdf_bytes[:200]  # header intact, body truncated
    with pytest.raises(PDFProcessingError):
        process_pdf("tender.pdf", corrupted)


def test_rejects_password_protected(encrypted_pdf_bytes):
    with pytest.raises(PDFProcessingError, match="password"):
        process_pdf("tender.pdf", encrypted_pdf_bytes)


def test_scanned_like_pdf_gives_ocr_message(scanned_like_pdf_bytes):
    with pytest.raises(PDFProcessingError, match="OCR"):
        process_pdf("scan.pdf", scanned_like_pdf_bytes)
