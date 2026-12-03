"""End-to-end UI test through Streamlit's AppTest harness.

The real app script runs, with the embedding model and Gemini replaced by
deterministic fakes (no network). This verifies wiring, session state, multi-doc
handling and the user-facing flows - NOT real model quality.
"""
import dataclasses
import json
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.conftest import FakeEmbedder, make_pdf

TIMEOUT = 60
APP = str(Path(__file__).resolve().parent.parent / "app.py")


def fake_generate(self, prompt, system_instruction=None, json_mode=False, temperature=0.1):
    if json_mode:
        if '"emd_amount"' in prompt:
            return json.dumps({
                "emd_amount": {"value": "Rs. 2,00,000", "page": 2, "status": "explicit"},
                "min_annual_turnover": {"value": "Rs. 5 crore", "page": 1, "status": "explicit"},
            })
        return "{}"
    if "Write the summary now" in prompt:
        return "## Tender Overview\nA test tender."
    if "EMD" in prompt.split("Question:")[-1]:
        return "The EMD is Rs. 2,00,000 [S1]."
    return "INSUFFICIENT_INFORMATION"


@pytest.fixture
def app(monkeypatch):
    import config.settings as cs
    import modules.embeddings as emb
    import modules.llm_service as llm

    st.cache_resource.clear()
    monkeypatch.setattr(emb, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(llm, "settings", dataclasses.replace(cs.settings, gemini_api_key="fake-key"))
    monkeypatch.setattr(llm.LLMService, "generate", fake_generate)
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception
    return at


def upload(at, name, data):
    at.file_uploader[0].upload(name, data, "application/pdf").run()
    assert not at.exception, at.exception


TENDER = make_pdf([
    "TENDER NOTICE No. ABC/2026/01 for road construction. Minimum annual turnover Rs. 5 crore.",
    "EMD amount is Rs. 2,00,000. Submission deadline 30 June 2026 at 3 PM.",
    "Required documents: registration certificate, audited financial statements.",
])
OTHER = make_pdf(["EMD amount is Rs. 9 lakh for the bridge project. Turnover Rs. 1 crore."])


def test_upload_indexes_and_analyses(app):
    upload(app, "tender.pdf", TENDER)
    docs = app.session_state["documents"]
    assert len(docs) == 1 and next(iter(docs.values())).num_pages == 3
    store = app.session_state["store"]
    doc_id = app.session_state["active_doc_id"]
    assert store.num_chunks(doc_id) > 0
    a = app.session_state["analysis"][doc_id]
    assert a.info.financial.emd_amount.value == "Rs. 2,00,000"
    assert a.summary.startswith("## Tender Overview")


def test_invalid_uploads_show_clear_errors(app):
    upload(app, "notes.pdf", b"this is not really a pdf " * 10)
    assert any("valid PDF" in e.value for e in app.error)
    assert app.session_state["documents"] == {}


def test_scanned_pdf_message(app):
    upload(app, "scan.pdf", make_pdf(["", ""]))
    assert any("OCR" in e.value for e in app.error)


def test_chatbot_answers_with_page_sources_and_clears(app):
    upload(app, "tender.pdf", TENDER)
    app.session_state["nav"] = "AI Chatbot"
    app.run()
    app.chat_input[0].set_value("What is the EMD amount?").run()
    assert not app.exception
    scope = next(iter(app.session_state["chats"]))
    hist = app.session_state["chats"][scope]
    assert [m["role"] for m in hist] == ["user", "assistant"]
    assert "2,00,000" in hist[1]["content"]
    assert hist[1]["sources"][0].page_number == 2
    # unrelated question -> honest "not enough information"
    app.chat_input[0].set_value("zebra giraffe astronomy").run()
    hist = app.session_state["chats"][scope]
    assert "does not contain sufficient information" in hist[3]["content"]
    assert hist[3]["sources"] == []
    # clear conversation
    next(b for b in app.button if b.label == "Clear chat").click().run()
    assert app.session_state["chats"][scope] == []


def test_multiple_documents_stay_separate_and_removable(app):
    upload(app, "tender.pdf", TENDER)
    first = app.session_state["active_doc_id"]
    upload(app, "bridge.pdf", OTHER)
    second = app.session_state["active_doc_id"]
    assert first != second and len(app.session_state["documents"]) == 2

    app.session_state["nav"] = "AI Chatbot"
    app.run()
    app.multiselect[0].set_value([second]).run()
    app.chat_input[0].set_value("What is the EMD amount?").run()
    hist = app.session_state["chats"][second]
    assert all(s.doc_id == second and s.filename == "bridge.pdf" for s in hist[1]["sources"])

    # remove the active (second) document
    app.session_state["nav"] = "Dashboard"
    app.run()
    next(b for b in app.button if "Remove this document" in b.label).click().run()
    assert second not in app.session_state["documents"]
    assert not app.session_state["store"].has_document(second)
    assert app.session_state["store"].has_document(first)
    assert second not in app.session_state["chats"]


def test_all_pages_render_without_exceptions(app):
    upload(app, "tender.pdf", TENDER)
    for page in ["Document Overview", "Tender Analysis", "Tender Summary", "AI Chatbot", "Source References"]:
        app.session_state["nav"] = page
        app.run()
        assert not app.exception, (page, app.exception)


def test_missing_api_key_is_reported(monkeypatch):
    import config.settings as cs
    import modules.embeddings as emb
    import modules.llm_service as llm

    st.cache_resource.clear()
    monkeypatch.setattr(emb, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(llm, "settings", dataclasses.replace(cs.settings, gemini_api_key=""))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    at.file_uploader[0].upload("tender.pdf", TENDER, "application/pdf").run()
    assert not at.exception
    assert any("API key is missing" in e.value for e in at.error)
    assert len(at.session_state["documents"]) == 1  # still indexed
