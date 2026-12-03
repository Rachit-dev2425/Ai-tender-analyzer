import json

import pytest

from modules.llm_service import LLMError
from modules.tender_extractor import ExtractedField, TenderInfo, extract_tender_info
from modules.summarizer import generate_summary
from tests.conftest import FakeLLM


def fld(value, page, status="explicit"):
    return {"value": value, "page": page, "status": status}


def test_schema_not_found_is_null_and_consistent():
    f = ExtractedField(value="x", page=3, status="not_found")
    assert f.value is None and f.page is None and not f.found
    f = ExtractedField(value=None, page=3, status="explicit")
    assert f.status == "not_found" and f.page is None


def test_zero_or_false_values_are_not_treated_as_missing():
    f = ExtractedField(value="No EMD required", page=2, status="explicit")
    assert f.found and f.value == "No EMD required"
    f = ExtractedField(value=False, page=2, status="explicit")
    assert f.found and f.value == "No"
    f = ExtractedField(value=0, page=2, status="explicit")
    assert f.found and f.value == "0"


def test_lenient_coercion_of_messy_model_output():
    f = ExtractedField(value=["a", "b"], page="Page 4", status="Explicit")
    assert f.value == "a; b" and f.page == 4 and f.status == "explicit"
    assert ExtractedField(status="bogus").status == "not_found"


def _financial_llm(prompt):
    if '"emd_amount"' in prompt:
        return json.dumps({
            "emd_amount": fld("Rs. 2,00,000", 2),
            "min_annual_turnover": fld("Rs. 5 crore", 1),
            "tender_fee": fld("Rs. 999", 77),   # page the model never saw
            "net_worth": fld("Positive net worth", 2, "inferred"),
        })
    return "{}"


def test_extraction_end_to_end_with_page_validation(fake_embedder, indexed_store, sample_doc):
    llm = FakeLLM(_financial_llm)
    info = extract_tender_info(sample_doc.doc_id, indexed_store, fake_embedder, llm, sample_doc.num_pages)
    assert isinstance(info, TenderInfo)
    fin = info.financial
    assert fin.emd_amount.value == "Rs. 2,00,000" and fin.emd_amount.page == 2
    assert fin.emd_amount.status == "explicit"
    assert fin.min_annual_turnover.page == 1
    # hallucinated page 77 is dropped and explicit is downgraded
    assert fin.tender_fee.page is None and fin.tender_fee.status == "inferred"
    assert fin.net_worth.status == "inferred"
    # untouched fields stay not_found (never invented)
    assert not fin.bank_guarantee.found
    assert info.errors == {}
    assert all(c["json_mode"] for c in llm.calls)


def test_markdown_fenced_json_is_parsed(fake_embedder, indexed_store, sample_doc):
    llm = FakeLLM(lambda p: "```json\n" + json.dumps({"emd_amount": fld("Rs. 2,00,000", 2)}) + "\n```")
    info = extract_tender_info(sample_doc.doc_id, indexed_store, fake_embedder, llm, 3)
    assert info.financial.emd_amount.found


def test_bad_json_in_one_section_is_reported_not_fatal(fake_embedder, indexed_store, sample_doc):
    def llm_fn(prompt):
        return "not json at all" if '"emd_amount"' in prompt else "{}"

    info = extract_tender_info(sample_doc.doc_id, indexed_store, fake_embedder, FakeLLM(llm_fn), 3)
    assert "financial" in info.errors and "parsed" in info.errors["financial"]


def test_llm_error_is_captured_per_section(fake_embedder, indexed_store, sample_doc):
    def llm_fn(prompt):
        raise LLMError("Gemini rate limit or quota reached.")

    info = extract_tender_info(sample_doc.doc_id, indexed_store, fake_embedder, FakeLLM(llm_fn), 3)
    assert info.errors and all("rate limit" in m for m in info.errors.values())


def test_irrelevant_document_makes_no_llm_calls(fake_embedder, sample_doc):
    from modules.pdf_processor import PageText, ProcessedDocument
    from modules.text_chunker import chunk_document
    from modules.vector_store import VectorStore

    doc = ProcessedDocument("9" * 64, "x.pdf", 1, [PageText(1, "zebra giraffe astronomy telescope galaxy planets")])
    store = VectorStore()
    ch = chunk_document(doc)
    store.add_document(doc.doc_id, doc.filename, ch, fake_embedder.embed_documents([c.text for c in ch]))
    llm = FakeLLM("{}")
    info = extract_tender_info(doc.doc_id, store, fake_embedder, llm, 1)
    assert llm.calls == [] and not info.financial.emd_amount.found


def test_summary_uses_context_and_facts(fake_embedder, indexed_store, sample_doc):
    info = TenderInfo()
    info.financial.emd_amount = ExtractedField(value="Rs. 2,00,000", page=2, status="explicit")
    llm = FakeLLM("## Tender Overview\nok")
    out = generate_summary(sample_doc.doc_id, indexed_store, fake_embedder, llm, info)
    assert out.startswith("## Tender Overview")
    prompt = llm.calls[0]["prompt"]
    assert "Rs. 2,00,000" in prompt and "page: 2" in prompt
    assert "Not found in the document" in llm.calls[0]["system"]


def test_summary_on_empty_store_raises(fake_embedder):
    from modules.vector_store import VectorStore

    with pytest.raises(ValueError):
        generate_summary("none", VectorStore(), fake_embedder, FakeLLM("x"))
