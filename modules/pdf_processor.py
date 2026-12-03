"""PDF validation and page-wise text extraction using PyMuPDF.

Public interface (kept stable for later stages):
    - PDFProcessingError
    - PageText, ProcessedDocument
    - validate_upload(filename, data, max_bytes) -> None   (raises PDFProcessingError)
    - process_pdf(filename, data) -> ProcessedDocument     (raises PDFProcessingError)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pymupdf as fitz  # PyMuPDF

from config.settings import settings
from utils.helpers import file_hash, safe_filename


class PDFProcessingError(Exception):
    """Raised with a user-friendly message when a PDF cannot be processed."""


@dataclass(frozen=True)
class PageText:
    page_number: int  # 1-based, matches what the user sees in a PDF viewer
    text: str

    @property
    def has_text(self) -> bool:
        return len(self.text.strip()) >= settings.min_chars_per_page


@dataclass
class ProcessedDocument:
    doc_id: str
    filename: str
    num_pages: int
    pages: list[PageText] = field(default_factory=list)
    size_bytes: int = 0

    @property
    def pages_with_text(self) -> int:
        return sum(1 for p in self.pages if p.has_text)

    @property
    def has_extractable_text(self) -> bool:
        return self.pages_with_text > 0

    @property
    def total_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)


def validate_upload(filename: str, data: bytes, max_bytes: int | None = None) -> None:
    """Cheap checks before touching the PDF parser."""
    max_bytes = max_bytes if max_bytes is not None else settings.max_upload_bytes
    if not filename or not filename.lower().endswith(".pdf"):
        raise PDFProcessingError(
            "Unsupported file type. Please upload a PDF file (.pdf)."
        )
    if not data:
        raise PDFProcessingError("The uploaded file is empty (0 bytes).")
    if len(data) > max_bytes:
        raise PDFProcessingError(
            f"File is too large ({len(data) / 1024 / 1024:.1f} MB). "
            f"The maximum allowed size is {max_bytes / 1024 / 1024:.0f} MB."
        )
    # Magic bytes: a PDF header may appear within the first 1024 bytes.
    if b"%PDF-" not in data[:1024]:
        raise PDFProcessingError(
            "This file does not look like a valid PDF (missing PDF header)."
        )


def process_pdf(filename: str, data: bytes) -> ProcessedDocument:
    """Validate and extract text page by page, preserving 1-based page numbers."""
    validate_upload(filename, data)

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # fitz raises several error types for bad files
        raise PDFProcessingError(
            "The PDF could not be opened. It may be corrupted."
        ) from exc

    try:
        if doc.needs_pass:
            raise PDFProcessingError(
                "This PDF is password-protected. Please remove the password "
                "and upload it again."
            )
        if doc.page_count == 0:
            raise PDFProcessingError("The PDF contains no pages.")

        pages: list[PageText] = []
        try:
            for index in range(doc.page_count):
                text = doc.load_page(index).get_text("text") or ""
                pages.append(PageText(page_number=index + 1, text=text))
        except Exception as exc:
            raise PDFProcessingError(
                "Text extraction failed partway through. The PDF may be corrupted."
            ) from exc

        result = ProcessedDocument(
            doc_id=file_hash(data),
            filename=safe_filename(filename),
            num_pages=doc.page_count,
            pages=pages,
            size_bytes=len(data),
        )
    finally:
        doc.close()

    ratio = result.pages_with_text / result.num_pages
    if not result.has_extractable_text or ratio < settings.min_text_page_ratio:
        raise PDFProcessingError(
            "No readable text was found. This looks like a scanned (image-based) "
            "PDF. This version does not include OCR, so scanned documents cannot "
            "be analyzed. Please upload a text-based PDF, or run the file through "
            "an OCR tool first."
        )
    return result


def render_page_png(data: bytes, page_number: int, zoom: float = 1.4) -> bytes:
    """Render one 1-based page of a PDF to PNG bytes (for source-reference viewing)."""
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise PDFProcessingError("The PDF could not be opened for preview.") from exc
    try:
        if not 1 <= page_number <= doc.page_count:
            raise PDFProcessingError(f"Page {page_number} does not exist in this document.")
        pix = doc.load_page(page_number - 1).get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        return pix.tobytes("png")
    finally:
        doc.close()
