"""AI Tender Analyzer – Streamlit entry point.

Pages: Dashboard · Document Overview · Tender Analysis · Tender Summary ·
       AI Chatbot · Source References
"""
from __future__ import annotations

import streamlit as st

from config.settings import settings
from modules.document_service import Analysis, ingest_pdf, run_analysis
from modules.embeddings import EmbeddingError, get_embedder
from modules.llm_service import LLMError, LLMService
from modules.pdf_processor import (
    PDFProcessingError,
    ProcessedDocument,
    render_page_png,
)
from modules.rag_pipeline import RAGPipeline
from modules.tender_extractor import TenderInfo
from modules.vector_store import VectorStore, VectorStoreError
from ui.components import inject_css, render_sources, render_tender_info
from utils.helpers import file_hash, human_size, short_id

st.set_page_config(page_title="AI Tender Analyzer", page_icon="📄", layout="wide")

PAGES = [
    "Dashboard",
    "Document Overview",
    "Tender Analysis",
    "Tender Summary",
    "AI Chatbot",
    "Source References",
]


# --------------------------------------------------------------------------- #
# Cached resources / session state
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading embedding model (first run downloads it)...")
def load_embedder():
    return get_embedder()


@st.cache_resource
def _llm_singleton():
    return LLMService()  # raises LLMError (not cached) if the key is missing


def get_llm():
    try:
        return _llm_singleton(), None
    except LLMError as exc:
        return None, str(exc)


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("store", VectorStore())
    ss.setdefault("documents", {})  # doc_id -> ProcessedDocument
    ss.setdefault("pdf_bytes", {})  # doc_id -> bytes (for page previews)
    ss.setdefault("analysis", {})  # doc_id -> Analysis
    ss.setdefault("failed_uploads", {})  # filename -> message
    ss.setdefault("chats", {})  # scope key -> list[message dict]
    ss.setdefault("active_doc_id", None)
    ss.setdefault("uploader_key", 0)
    ss.setdefault("view_source", None)  # (doc_id, page)
    ss.setdefault("nav", PAGES[0])


def open_source(doc_id: str, page: int) -> None:
    st.session_state["view_source"] = (doc_id, page)
    st.session_state["nav"] = "Source References"


def active_doc() -> ProcessedDocument | None:
    ss = st.session_state
    return ss["documents"].get(ss["active_doc_id"])


# --------------------------------------------------------------------------- #
# Processing
# --------------------------------------------------------------------------- #
def process_uploads(files) -> None:
    ss = st.session_state
    for up in files:
        data = up.getvalue()
        if file_hash(data) in ss["documents"]:
            continue
        with st.status(f"Processing {up.name}", expanded=True) as status:
            bar = st.progress(0.0)

            def progress(msg: str, frac: float) -> None:
                bar.progress(frac, text=msg)

            try:
                embedder = load_embedder()
                doc = ingest_pdf(up.name, data, ss["store"], embedder, progress)
            except (PDFProcessingError, EmbeddingError, VectorStoreError) as exc:
                ss["failed_uploads"][up.name] = str(exc)
                status.update(label=f"{up.name}: failed", state="error")
                continue
            except Exception:
                ss["failed_uploads"][up.name] = (
                    "Unexpected error while processing this file. Please try another PDF."
                )
                status.update(label=f"{up.name}: failed", state="error")
                continue

            ss["documents"][doc.doc_id] = doc
            ss["pdf_bytes"][doc.doc_id] = data
            ss["failed_uploads"].pop(up.name, None)
            ss["active_doc_id"] = doc.doc_id
            status.update(label=f"{up.name}: indexed", state="complete")

            analyze(doc, status_label=f"Analysing {up.name}")


def analyze(doc: ProcessedDocument, status_label: str = "Analysing document") -> None:
    """Run structured extraction + summary once; results are cached in session state."""
    ss = st.session_state
    llm, err = get_llm()
    if llm is None:
        ss["analysis"][doc.doc_id] = Analysis(
            info=TenderInfo(),
            summary=None,
            summary_error=err,
        )
        st.error(err)
        return
    with st.status(status_label, expanded=True) as status:
        bar = st.progress(0.0)
        try:
            result = run_analysis(
                doc,
                ss["store"],
                load_embedder(),
                llm,
                lambda m, f: bar.progress(f, text=m),
            )
        except (EmbeddingError, VectorStoreError, LLMError) as exc:
            status.update(label="Analysis failed", state="error")
            st.error(str(exc))
            return
        ss["analysis"][doc.doc_id] = result
        has_err = bool(result.info.errors) or result.summary_error
        status.update(
            label="Analysis finished with some issues" if has_err else "Analysis complete",
            state="error" if has_err else "complete",
        )


def remove_document(doc_id: str) -> None:
    ss = st.session_state
    ss["store"].remove_document(doc_id)
    for key in ("documents", "pdf_bytes", "analysis"):
        ss[key].pop(doc_id, None)
    for scope in [k for k in ss["chats"] if doc_id in k.split("|")]:
        del ss["chats"][scope]
    if ss.get("view_source") and ss["view_source"][0] == doc_id:
        ss["view_source"] = None
    ss["active_doc_id"] = next(iter(ss["documents"]), None)
    ss["uploader_key"] += 1  # resets the uploader so the file isn't re-ingested


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def render_sidebar() -> None:
    ss = st.session_state
    with st.sidebar:
        st.title("📄 AI Tender Analyzer")
        st.radio("Navigate", PAGES, key="nav", label_visibility="collapsed")
        st.divider()
        docs: dict[str, ProcessedDocument] = ss["documents"]
        if docs:
            ids = list(docs)
            if ss["active_doc_id"] not in ids:
                ss["active_doc_id"] = ids[0]
            ss["active_doc_id"] = st.selectbox(
                "Active document",
                ids,
                index=ids.index(ss["active_doc_id"]),
                format_func=lambda i: docs[i].filename,
            )
            st.button(
                "🗑 Remove this document",
                use_container_width=True,
                on_click=remove_document,
                args=(ss["active_doc_id"],),
            )
        else:
            st.caption("No documents loaded.")
        llm, err = get_llm()
        st.divider()
        st.caption("Gemini: ✅ configured" if llm else "Gemini: ⚠️ API key missing")


def need_doc() -> ProcessedDocument | None:
    doc = active_doc()
    if doc is None:
        st.info("Upload a tender PDF on the **Dashboard** page first.")
    return doc


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_dashboard() -> None:
    ss = st.session_state
    st.markdown(
        '<div class="hero"><h1>AI Tender Analyzer</h1>'
        "<p>Upload tender PDFs to automatically extract eligibility, financial and "
        "technical requirements, key dates and required documents — and ask questions "
        "answered only from the document, with page references.</p></div>",
        unsafe_allow_html=True,
    )
    with st.expander("How to use", expanded=not ss["documents"]):
        st.markdown(
            f"1. Upload one or more **text-based** tender PDFs (max {settings.max_upload_mb} MB each).\n"
            "2. Wait while the document is indexed and analysed automatically.\n"
            "3. Review **Tender Analysis** and **Tender Summary**.\n"
            "4. Ask questions in **AI Chatbot**; check evidence in **Source References**.\n\n"
            "_Scanned (image-only) PDFs are not supported because this version has no OCR._"
        )

    files = st.file_uploader(
        "Upload tender PDF(s)",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploader_{ss['uploader_key']}",
    )
    if files:
        process_uploads(files)

    for name, msg in ss["failed_uploads"].items():
        st.error(f"**{name}** — {msg}")

    if ss["documents"]:
        st.subheader("Processing status")
        for doc in ss["documents"].values():
            a = ss["analysis"].get(doc.doc_id)
            if a is None:
                state = "Indexed · not analysed"
            elif a.info.errors or a.summary_error:
                state = "Indexed · analysis incomplete"
            else:
                state = "Indexed · analysed ✅"
            st.write(f"**{doc.filename}** — {doc.num_pages} pages — {state}")


def page_overview() -> None:
    doc = need_doc()
    if not doc:
        return
    st.header("Document Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pages", doc.num_pages)
    c2.metric("Pages with text", f"{doc.pages_with_text}/{doc.num_pages}")
    c3.metric("Indexed chunks", st.session_state["store"].num_chunks(doc.doc_id))
    c4.metric("Size", human_size(doc.size_bytes))
    st.write(f"**Filename:** {doc.filename}  ·  **ID:** `{short_id(doc.doc_id)}`")
    st.success("Text extracted and indexed — ready for analysis and questions.")
    a = st.session_state["analysis"].get(doc.doc_id)
    if a:
        i = a.info
        st.subheader("Key facts")
        k1, k2, k3 = st.columns(3)
        k1.metric("Submission deadline", i.dates.submission_deadline.value or "Not found")
        k2.metric("EMD", i.financial.emd_amount.value or "Not found")
        k3.metric("Min. turnover", i.financial.min_annual_turnover.value or "Not found")
    with st.expander("Preview extracted text by page"):
        page_no = st.number_input("Page", 1, doc.num_pages, 1, key="ov_page")
        st.text(doc.pages[page_no - 1].text[:4000] or "(no text on this page)")


def retry_buttons(doc: ProcessedDocument) -> None:
    if st.button("🔄 Re-run analysis", key=f"rerun_{doc.doc_id}"):
        analyze(doc)
        st.rerun()


def page_analysis() -> None:
    doc = need_doc()
    if not doc:
        return
    st.header("Tender Analysis")
    st.caption(
        "Each value shows whether it is **stated** in the document, **inferred**, or "
        "**not found**, with its source page. Nothing is guessed to fill gaps."
    )
    a = st.session_state["analysis"].get(doc.doc_id)
    if a is None:
        st.info("This document has not been analysed yet.")
        llm, err = get_llm()
        if llm is None:
            st.error(err)
        elif st.button("Analyse now"):
            analyze(doc)
            st.rerun()
        return
    if a.info.errors:
        st.warning("Some sections could not be extracted. You can retry below.")
    render_tender_info(a.info)
    retry_buttons(doc)


def page_summary() -> None:
    doc = need_doc()
    if not doc:
        return
    st.header("Tender Summary")
    a = st.session_state["analysis"].get(doc.doc_id)
    if a is None:
        st.info("Run the analysis first (Dashboard upload does this automatically).")
        retry_buttons(doc)
        return
    if a.summary:
        st.markdown(a.summary)
        st.download_button(
            "⬇ Download summary (.md)",
            a.summary,
            file_name=f"{doc.filename.rsplit('.', 1)[0]}_summary.md",
        )
    else:
        st.error(a.summary_error or "No summary available.")
    retry_buttons(doc)


def page_chat() -> None:
    ss = st.session_state
    docs: dict[str, ProcessedDocument] = ss["documents"]
    if not docs:
        st.info("Upload a tender PDF on the **Dashboard** page first.")
        return
    st.header("AI Tender Chatbot")

    ids = list(docs)
    default = [ss["active_doc_id"]] if ss["active_doc_id"] in ids else ids[:1]
    selected = st.multiselect(
        "Documents to search",
        ids,
        default=default,
        format_func=lambda i: docs[i].filename,
        key="chat_docs",
    )
    if not selected:
        st.warning("Select at least one document.")
        return

    scope = "|".join(sorted(selected))
    history: list[dict] = ss["chats"].setdefault(scope, [])

    top = st.columns([6, 1.2])
    top[0].caption(
        "Answers come only from the selected document(s). If the document doesn't "
        "contain the answer, the assistant will say so."
    )
    if top[1].button("Clear chat"):
        ss["chats"][scope] = []
        st.rerun()

    for idx, msg in enumerate(history):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"Sources ({len(msg['sources'])})"):
                    render_sources(msg["sources"], f"src_{scope[:8]}_{idx}", open_source)

    question = st.chat_input("Ask about eligibility, EMD, deadlines, documents...")
    if question is None:
        return
    if not question.strip():
        st.warning("Please enter a question.")
        return

    llm, err = get_llm()
    if llm is None:
        st.error(err)
        return

    with st.chat_message("user"):
        st.markdown(question)
    prior = [{"role": m["role"], "content": m["content"]} for m in history]
    with st.chat_message("assistant"):
        with st.spinner("Searching the document and writing an answer..."):
            try:
                pipeline = RAGPipeline(load_embedder(), ss["store"], llm)
                result = pipeline.answer(question, selected, history=prior)
            except ValueError as exc:
                st.warning(str(exc))
                return
            except (LLMError, EmbeddingError, VectorStoreError) as exc:
                st.error(str(exc))
                return
        st.markdown(result.answer)
    history.append({"role": "user", "content": question, "sources": []})
    history.append({"role": "assistant", "content": result.answer, "sources": result.sources})
    st.rerun()


def page_sources() -> None:
    ss = st.session_state
    docs: dict[str, ProcessedDocument] = ss["documents"]
    if not docs:
        st.info("Upload a tender PDF on the **Dashboard** page first.")
        return
    st.header("Source References")

    # Citations gathered from this session's chats
    answers = []
    for scope, hist in ss["chats"].items():
        for i, m in enumerate(hist):
            if m["role"] == "assistant" and m.get("sources"):
                q = hist[i - 1]["content"] if i > 0 else ""
                answers.append((q, m))
    if answers:
        st.subheader("Evidence for chatbot answers")
        labels = [f"{k + 1}. {q[:80]}" for k, (q, _) in enumerate(answers)]
        choice = st.selectbox("Choose a question", range(len(answers)), format_func=lambda k: labels[k])
        q, m = answers[choice]
        st.markdown(m["content"])
        render_sources(m["sources"], f"srcpg_{choice}", open_source)
    else:
        st.caption("Ask a question in the chatbot to see its supporting pages here.")

    st.subheader("View a PDF page")
    ids = list(docs)
    view = ss.get("view_source")
    d_index = ids.index(view[0]) if view and view[0] in ids else ids.index(ss["active_doc_id"])
    doc_id = st.selectbox("Document", ids, index=d_index, format_func=lambda i: docs[i].filename, key="sr_doc")
    doc = docs[doc_id]
    start = view[1] if view and view[0] == doc_id else 1
    page_no = st.number_input("Page", 1, doc.num_pages, min(start, doc.num_pages), key=f"sr_page_{doc_id}_{start}")
    left, right = st.columns(2)
    with left:
        try:
            st.image(render_page_png(ss["pdf_bytes"][doc_id], int(page_no)), caption=f"{doc.filename} — page {int(page_no)}")
        except PDFProcessingError as exc:
            st.error(str(exc))
    with right:
        st.markdown("**Extracted text**")
        st.text(doc.pages[int(page_no) - 1].text[:4000] or "(no text on this page)")


# --------------------------------------------------------------------------- #
def main() -> None:
    init_state()
    inject_css()
    render_sidebar()
    {
        "Dashboard": page_dashboard,
        "Document Overview": page_overview,
        "Tender Analysis": page_analysis,
        "Tender Summary": page_summary,
        "AI Chatbot": page_chat,
        "Source References": page_sources,
    }[st.session_state["nav"]]()


main()
