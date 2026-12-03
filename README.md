# AI Tender Analyzer – Mini Version

Upload tender PDFs, automatically extract eligibility / financial / technical requirements, dates and required documents, get a structured summary, and chat with the document. Answers come **only from the uploaded PDF** via a Retrieval-Augmented Generation (RAG) pipeline, with page-level source references.

**Stack:** Python · Streamlit · PyMuPDF · Sentence-Transformers · FAISS · Google Gemini (`google-genai`) · Pydantic · python-dotenv

## Features

- PDF upload with validation (extension, `%PDF-` header, size limit, empty / corrupted / password-protected / scanned detection with clear messages)
- Page-aware chunking: every chunk maps to exactly one source page
- One isolated FAISS index per document – multiple PDFs never mix contents or citations
- Automatic structured extraction (6 sections, 28 fields) validated by Pydantic; every field is `explicit`, `inferred` or `not_found`, with its source page
- Structured tender summary (Markdown, downloadable)
- Chatbot with conversation memory, follow-ups, `[S#]` citations mapped to real retrieved chunks, source excerpts, and a "no sufficient information" answer when the document lacks it
- Source Reference page: rendered PDF page + extracted text for any cited page
- Prompt-injection hardening: PDF text is passed as delimited, untrusted data

## Architecture

```
PDF ─► pdf_processor ─► text_chunker ─► embeddings ─► vector_store (FAISS, per doc)
                                                           │
 question ─► embeddings ─► vector_store.search ─► rag_pipeline ─► llm_service (Gemini) ─► cited answer
                                                           │
                              tender_extractor (Pydantic) ─┴─► summarizer
```

```
AI-Tender-Analyzer/
├── app.py                    Streamlit entry point (navigation, session state, pages)
├── config/settings.py        env-based configuration
├── modules/
│   ├── pdf_processor.py      validation, page-wise extraction, page rendering
│   ├── text_chunker.py       cleaning + page-aware chunking
│   ├── embeddings.py         Sentence-Transformers wrapper (singleton)
│   ├── vector_store.py       FAISS per-document indexes
│   ├── llm_service.py        Gemini client, retries, error classification
│   ├── rag_pipeline.py       retrieval → prompt → answer → citations
│   ├── tender_extractor.py   Pydantic schema + section-wise extraction
│   ├── summarizer.py         summary generation
│   └── document_service.py   ingest + analysis orchestration
├── prompts/templates.py      all prompt text
├── ui/components.py          Streamlit rendering helpers
├── utils/helpers.py
├── scripts/make_sample_tender.py   generates a SYNTHETIC sample tender
├── sample_documents/         sample + your own PDFs for integration tests
└── tests/
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
# edit .env and set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey)
streamlit run app.py
```

The first run downloads the embedding model (`all-MiniLM-L6-v2`, ~90 MB) – internet required once.
Try it with `sample_documents/sample_tender_synthetic.pdf` (fictional tender, safe to share).

## Configuration (`.env`)

| Variable | Default | Meaning |
| --- | --- | --- |
| `GEMINI_API_KEY` | – | required; never commit |
| `GEMINI_MODEL` | `gemini-2.5-flash` | change if Google retires/renames the model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | |
| `MAX_UPLOAD_MB` | 25 | |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 150 | characters |
| `TOP_K` | 5 | chunks retrieved per question |
| `MIN_RELEVANCE_SCORE` | 0.2 | cosine threshold below which chunks are ignored |
| `LLM_TIMEOUT_S` | 60 | |

## Tests

```bash
pytest -v                          # offline suite (fake embedder + fake LLM)
RUN_LIVE_TESTS=1 pytest -v tests/test_integration_sample.py   # also uses real Gemini (needs key)
```

### What is verified, and what is not

| Area | Verified how |
| --- | --- |
| PDF extraction, page numbers, invalid/corrupt/encrypted/scanned/oversized files | unit tests on generated PDFs |
| Chunking, overlap, page metadata, no content loss | unit tests |
| FAISS indexing, top-k, thresholding, multi-document isolation, removal, sync checks | unit tests (deterministic fake embedder) |
| RAG flow, citation→page mapping, not-found handling, follow-ups, injection text stays in data block | unit tests with a fake LLM |
| Extraction schema validation, page validation, partial failures | unit tests with a fake LLM |
| Gemini error handling (retries, rate limit, bad key, timeout) | unit tests with simulated errors |
| Streamlit flows (upload, errors, chat, multi-doc, remove, all pages, missing key) | `AppTest` end-to-end with fakes |
| **Real embedding model quality & the 0.2 threshold** | tests exist but skip offline – **run them locally** |
| **Real Gemini answers/extraction accuracy** | live test exists – **run locally with your key** |
| **Visual look of the UI in a browser** | manual check |
| Accuracy on real-world tender PDFs | **manual check** – add PDFs to `sample_documents/` |

## Known limitations

- No OCR: scanned PDFs are rejected with a clear message.
- Extraction makes ~7 Gemini calls per document; free-tier rate limits may require using "Re-run analysis".
- Tables in PDFs are extracted as plain text and may lose structure.
- Sessions are in memory: documents and chats are lost on refresh/restart.
- Output is decision support, not legal advice – always verify against the original tender.

## Security notes

- API key only in `.env` (git-ignored); never logged or shown in the UI.
- Uploads validated by extension, magic bytes and size; PDF content is never executed.
- Document text is treated as untrusted data; the system prompt forbids following instructions inside it.

## Publish to GitHub

```bash
git init && git add . && git status     # confirm .env is NOT listed
git commit -m "AI Tender Analyzer"
git branch -M main
git remote add origin https://github.com/<you>/AI-Tender-Analyzer.git
git push -u origin main
```
