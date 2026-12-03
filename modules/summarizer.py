"""Structured tender summary generation.

Public interface:
    - generate_summary(doc_id, store, embedder, llm, info=None) -> str   (Markdown)
"""
from __future__ import annotations

from modules.rag_pipeline import format_context
from modules.tender_extractor import TenderInfo
from prompts.templates import SUMMARY_SYSTEM, SUMMARY_USER

_QUERIES = [
    "tender overview scope of work description",
    "eligibility criteria qualification requirements",
    "financial requirements turnover net worth EMD tender fee bank guarantee",
    "technical requirements specifications equipment experience",
    "important dates deadline submission bid opening pre-bid",
    "documents required to be submitted with bid",
    "contract conditions payment terms penalty liquidated damages period of completion",
    "disqualification rejection of bid non-responsive conditions blacklisting",
]
_MAX_CHUNKS = 20


def generate_summary(doc_id, store, embedder, llm, info: TenderInfo | None = None) -> str:
    from config.settings import settings

    seen, results = set(), []
    for q in _QUERIES:
        for r in store.search(
            embedder.embed_query(q), [doc_id], top_k=4, min_score=settings.min_relevance_score
        ):
            if r.chunk.chunk_id not in seen:
                seen.add(r.chunk.chunk_id)
                results.append(r)
    if not results:
        raise ValueError("No relevant content was found in this document to summarise.")
    results.sort(key=lambda r: (r.chunk.page_number, r.chunk.chunk_id))
    results = results[:_MAX_CHUNKS]

    prompt = SUMMARY_USER.format(
        context=format_context(results),
        facts=(info.as_facts_text() if info else "(none)"),
    )
    return llm.generate(prompt, system_instruction=SUMMARY_SYSTEM, temperature=0.2)
