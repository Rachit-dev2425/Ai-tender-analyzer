"""Reusable Streamlit rendering helpers (no business logic)."""
from __future__ import annotations

import streamlit as st

from modules.tender_extractor import SECTIONS, ExtractedField, TenderInfo

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.75rem;
        font-weight:600; letter-spacing:.02em;}
.badge-explicit {background:#e6f4ea; color:#137333;}
.badge-inferred {background:#fef7e0; color:#b06000;}
.badge-not_found {background:#eceff1; color:#5f6368;}
.field-label {font-size:0.8rem; color:#5f6368; margin-bottom:2px;}
.field-value {font-size:1rem; line-height:1.4;}
.page-chip {font-size:0.8rem; color:#1a73e8; font-weight:600;}
.hero {padding:1.2rem 1.4rem; border-radius:14px;
       background:linear-gradient(135deg,#e8f0fe 0%,#f3e8fd 100%); margin-bottom:1rem;}
.hero h1 {margin:0 0 .3rem 0; font-size:1.8rem; color:#1f2937;}
.hero p {margin:0; color:#374151;}
</style>
"""

STATUS_LABEL = {
    "explicit": "Stated in document",
    "inferred": "Inferred",
    "not_found": "Not found",
}


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def badge(status: str) -> str:
    return f'<span class="badge badge-{status}">{STATUS_LABEL.get(status, status)}</span>'


def render_field(title: str, ef: ExtractedField) -> None:
    c1, c2, c3 = st.columns([2.2, 5, 1.6])
    c1.markdown(f'<div class="field-label">{title}</div>', unsafe_allow_html=True)
    if ef.found:
        c2.markdown(ef.value)  # markdown-safe: value is model text, not HTML
    else:
        c2.markdown("*Not found in the document*")
    right = badge(ef.status)
    if ef.page:
        right += f' <span class="page-chip">p. {ef.page}</span>'
    c3.markdown(right, unsafe_allow_html=True)


def render_tender_info(info: TenderInfo) -> None:
    for key, (title, model) in SECTIONS.items():
        section = getattr(info, key)
        found = sum(getattr(section, n).found for n in model.model_fields)
        total = len(model.model_fields)
        with st.expander(f"{title}  ·  {found}/{total} found", expanded=(key == "general")):
            if key in info.errors:
                st.error(info.errors[key])
            for name, fld in model.model_fields.items():
                render_field(fld.title, getattr(section, name))
                st.divider()


def render_sources(sources, key_prefix: str, on_open=None) -> None:
    """List cited excerpts with file + page. `on_open(doc_id, page)` shows the page."""
    for i, s in enumerate(sources):
        st.markdown(f"**{s.filename}** · page **{s.page_number}** · relevance {s.score:.2f}")
        st.caption(s.excerpt)
        if on_open:
            st.button(
                f"View page {s.page_number} in Source References",
                key=f"{key_prefix}_{i}",
                on_click=on_open,
                args=(s.doc_id, s.page_number),
            )
        if i < len(sources) - 1:
            st.divider()
