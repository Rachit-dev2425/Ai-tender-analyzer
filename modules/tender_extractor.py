"""Automatic structured tender information extraction.

Public interface:
    - ExtractedField(value, page, status)       status: explicit | inferred | not_found
    - GeneralInfo, Eligibility, Financial, Technical, ImportantDates, RequiredDocuments
    - TenderInfo(general, eligibility, financial, technical, dates, documents, errors)
    - SECTIONS: ordered {section_key: (title, model_class)}
    - extract_tender_info(doc_id, store, embedder, llm, num_pages) -> TenderInfo

Reliability rules enforced by the schema/validators (not just the prompt):
    * not_found fields always have value=None and page=None
    * a missing value is never confused with zero/false ("No EMD required" is a real value)
    * a field claimed as explicit/inferred but with no value becomes not_found
    * a page number the model could not have seen is discarded and the field is
      downgraded from explicit to inferred (unverifiable)
"""
from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from config.settings import settings
from modules.llm_service import LLMError
from modules.rag_pipeline import format_context
from prompts.templates import EXTRACT_SYSTEM, EXTRACT_USER

Status = Literal["explicit", "inferred", "not_found"]


class ExtractedField(BaseModel):
    value: str | None = None
    page: int | None = None
    status: Status = "not_found"

    @field_validator("value", mode="before")
    @classmethod
    def _coerce_value(cls, v):
        if v is None:
            return None
        if isinstance(v, bool):  # keep False/True as real answers
            return "Yes" if v else "No"
        if isinstance(v, (list, tuple)):
            v = "; ".join(str(x) for x in v if str(x).strip())
        v = str(v).strip()
        return v or None

    @field_validator("page", mode="before")
    @classmethod
    def _coerce_page(cls, v):
        if v is None or v == "":
            return None
        if isinstance(v, str):
            m = re.search(r"\d+", v)
            return int(m.group()) if m else None
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    @field_validator("status", mode="before")
    @classmethod
    def _coerce_status(cls, v):
        v = str(v or "").strip().lower().replace(" ", "_")
        return v if v in ("explicit", "inferred", "not_found") else "not_found"

    @model_validator(mode="after")
    def _consistency(self):
        if self.status == "not_found" or self.value is None:
            self.status, self.value, self.page = "not_found", None, None
        return self

    @property
    def found(self) -> bool:
        return self.status != "not_found"


def _f(title: str) -> ExtractedField:
    return Field(default_factory=ExtractedField, title=title)


class GeneralInfo(BaseModel):
    tender_title: ExtractedField = _f("Tender title")
    reference_number: ExtractedField = _f("Tender reference number")
    issuing_organization: ExtractedField = _f("Issuing organization")
    description: ExtractedField = _f("Tender description")
    project_location: ExtractedField = _f("Project location")


class Eligibility(BaseModel):
    min_years_experience: ExtractedField = _f("Minimum years of experience")
    registration_requirements: ExtractedField = _f("Company registration requirements")
    previous_project_experience: ExtractedField = _f("Previous project experience")
    required_certifications: ExtractedField = _f("Required certifications")
    other_conditions: ExtractedField = _f("Other eligibility conditions")


class Financial(BaseModel):
    min_annual_turnover: ExtractedField = _f("Minimum annual turnover")
    net_worth: ExtractedField = _f("Net worth requirement")
    emd_amount: ExtractedField = _f("EMD amount")
    tender_fee: ExtractedField = _f("Tender fee")
    bank_guarantee: ExtractedField = _f("Bank guarantee requirements")
    financial_criteria: ExtractedField = _f("Financial qualification criteria")


class Technical(BaseModel):
    specifications: ExtractedField = _f("Required technical specifications")
    qualifications: ExtractedField = _f("Technical qualifications")
    equipment: ExtractedField = _f("Equipment / infrastructure requirements")
    certifications: ExtractedField = _f("Required technical certifications")
    past_projects: ExtractedField = _f("Past project requirements")


class ImportantDates(BaseModel):
    publication_date: ExtractedField = _f("Tender publication date")
    prebid_meeting: ExtractedField = _f("Pre-bid meeting date")
    clarification_deadline: ExtractedField = _f("Clarification deadline")
    submission_deadline: ExtractedField = _f("Submission deadline")
    bid_opening: ExtractedField = _f("Bid opening date")


class RequiredDocuments(BaseModel):
    registration_documents: ExtractedField = _f("Company registration documents")
    financial_statements: ExtractedField = _f("Financial statements")
    experience_certificates: ExtractedField = _f("Experience certificates")
    technical_certificates: ExtractedField = _f("Technical certificates")
    other_documents: ExtractedField = _f("Other supporting documents")


class TenderInfo(BaseModel):
    general: GeneralInfo = Field(default_factory=GeneralInfo)
    eligibility: Eligibility = Field(default_factory=Eligibility)
    financial: Financial = Field(default_factory=Financial)
    technical: Technical = Field(default_factory=Technical)
    dates: ImportantDates = Field(default_factory=ImportantDates)
    documents: RequiredDocuments = Field(default_factory=RequiredDocuments)
    errors: dict[str, str] = Field(default_factory=dict)  # section -> user-facing message

    def as_facts_text(self) -> str:
        """Compact text of found facts, fed to the summary prompt."""
        lines = []
        for key, (title, _) in SECTIONS.items():
            sec = getattr(self, key)
            for name, fld in type(sec).model_fields.items():
                ef: ExtractedField = getattr(sec, name)
                if ef.found:
                    pg = f", p.{ef.page}" if ef.page else ""
                    lines.append(f"- {title} / {fld.title}: {ef.value} ({ef.status}{pg})")
        return "\n".join(lines) or "(no structured facts extracted)"


SECTIONS: dict[str, tuple[str, type[BaseModel]]] = {
    "general": ("General Information", GeneralInfo),
    "eligibility": ("Eligibility Criteria", Eligibility),
    "financial": ("Financial Requirements", Financial),
    "technical": ("Technical Requirements", Technical),
    "dates": ("Important Dates", ImportantDates),
    "documents": ("Required Documents", RequiredDocuments),
}

# Several differently-worded queries per section to handle format/wording variations.
SECTION_QUERIES: dict[str, list[str]] = {
    "general": [
        "tender title name of work notice inviting tender",
        "tender reference number NIT number bid number",
        "issuing organization department authority purchaser",
        "project description scope of work location site",
    ],
    "eligibility": [
        "eligibility criteria qualification of bidder",
        "minimum years of experience similar works completed",
        "registration certificate company incorporation GST PAN licence",
        "required certifications ISO eligibility conditions",
    ],
    "financial": [
        "minimum annual turnover average turnover last three financial years",
        "net worth financial capacity solvency",
        "earnest money deposit EMD bid security amount",
        "tender fee document cost bank guarantee performance security",
    ],
    "technical": [
        "technical specifications requirements of work",
        "technical qualification technical eligibility criteria",
        "equipment machinery infrastructure requirement",
        "similar past projects experience certification",
    ],
    "dates": [
        "tender publication date issue date",
        "pre-bid meeting date clarification last date queries",
        "last date and time of bid submission due date",
        "bid opening date technical bid opening",
    ],
    "documents": [
        "documents to be submitted along with bid",
        "registration certificates audited financial statements balance sheet",
        "experience certificates completion certificates work orders",
        "technical certificates other supporting documents checklist",
    ],
}

_MAX_CHUNKS_PER_SECTION = 12
_PER_QUERY_K = 4


def _parse_json(raw: str) -> dict:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            raise
        data = json.loads(m.group())
    if not isinstance(data, dict):
        raise json.JSONDecodeError("not an object", text, 0)
    return data


def _schema_hint(model: type[BaseModel]) -> str:
    return "\n".join(f'- "{name}": {f.title}' for name, f in model.model_fields.items())


def _gather(store, embedder, doc_id: str, queries: list[str]):
    seen, results = set(), []
    for q in queries:
        qv = embedder.embed_query(q)
        for r in store.search(
            qv, [doc_id], top_k=_PER_QUERY_K, min_score=settings.min_relevance_score
        ):
            if r.chunk.chunk_id not in seen:
                seen.add(r.chunk.chunk_id)
                results.append(r)
    results.sort(key=lambda r: (r.chunk.page_number, r.chunk.chunk_id))
    return results[:_MAX_CHUNKS_PER_SECTION]


def _extract_section(key, model, results, llm, num_pages):
    seen_pages = {r.chunk.page_number for r in results}
    prompt = EXTRACT_USER.format(
        context=format_context(results), schema_hint=_schema_hint(model)
    )
    raw = llm.generate(prompt, system_instruction=EXTRACT_SYSTEM, json_mode=True, temperature=0.0)
    data = _parse_json(raw)

    cleaned = {}
    for name in model.model_fields:
        entry = data.get(name)
        if isinstance(entry, dict):
            cleaned[name] = entry
        elif entry is None:
            cleaned[name] = {}
        else:  # model returned a bare value instead of the field object
            cleaned[name] = {"value": entry, "status": "inferred"}
    section = model.model_validate(cleaned)

    for name in model.model_fields:
        ef: ExtractedField = getattr(section, name)
        if not ef.found:
            continue
        if ef.page is not None and (ef.page < 1 or ef.page > num_pages or ef.page not in seen_pages):
            ef.page = None
            if ef.status == "explicit":
                ef.status = "inferred"  # source page could not be verified
    return section


def extract_tender_info(doc_id: str, store, embedder, llm, num_pages: int) -> TenderInfo:
    """Run section-wise extraction. One failing section never discards the others."""
    info = TenderInfo()
    for key, (title, model) in SECTIONS.items():
        try:
            results = _gather(store, embedder, doc_id, SECTION_QUERIES[key])
            if not results:
                continue  # leaves every field as not_found, no API call spent
            setattr(info, key, _extract_section(key, model, results, llm, num_pages))
        except LLMError as exc:
            info.errors[key] = str(exc)
        except (json.JSONDecodeError, ValidationError):
            info.errors[key] = (
                f"The AI response for '{title}' could not be parsed. Please retry."
            )
    return info
