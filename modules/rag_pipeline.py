"""RAG pipeline: question -> embed -> FAISS search -> grounded prompt -> Gemini -> cited answer.

Public interface:
    - Source(doc_id, filename, page_number, excerpt, score, label)
    - RAGAnswer(answer, sources, grounded)
    - format_context(results) -> str                (shared with extractor/summarizer)
    - RAGPipeline(embedder, store, llm)
        .answer(question, doc_ids, history=None, top_k=None) -> RAGAnswer
        .retrieve(query, doc_ids, top_k=None) -> list[SearchResult]

`llm` only needs a `.generate(prompt, system_instruction=..., json_mode=..., temperature=...)`
method, so tests can inject a fake.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from config.settings import settings
from modules.vector_store import SearchResult, VectorStore
from prompts.templates import (
    NOT_FOUND_MESSAGE,
    NOT_FOUND_TOKEN,
    QA_SYSTEM,
    QA_USER,
)

_CITE = re.compile(r"\[S(\d+)\]")
_MAX_HISTORY_TURNS = 4
_MAX_EXCERPT_CHARS = 600


@dataclass(frozen=True)
class Source:
    doc_id: str
    filename: str
    page_number: int
    excerpt: str
    score: float
    label: str  # "S1", "S2", ...


@dataclass
class RAGAnswer:
    answer: str
    sources: list[Source] = field(default_factory=list)
    grounded: bool = True  # False when the document had no sufficient information


def format_context(results: list[SearchResult]) -> str:
    """Numbered excerpts with filename + page so the LLM can cite precisely."""
    blocks = []
    for i, r in enumerate(results, start=1):
        c = r.chunk
        blocks.append(f"[S{i}] (file: {c.filename}, page: {c.page_number})\n{c.text}")
    return "\n\n".join(blocks)


def _format_history(history: list[dict] | None) -> str:
    if not history:
        return "(none)"
    turns = history[-_MAX_HISTORY_TURNS * 2 :]
    lines = []
    for m in turns:
        role = "User" if m.get("role") == "user" else "Assistant"
        content = (m.get("content") or "").strip().replace("\n", " ")
        lines.append(f"{role}: {content[:500]}")
    return "\n".join(lines)


class RAGPipeline:
    def __init__(self, embedder, store: VectorStore, llm):
        self.embedder = embedder
        self.store = store
        self.llm = llm

    def retrieve(
        self, query: str, doc_ids: list[str], top_k: int | None = None
    ) -> list[SearchResult]:
        qvec = self.embedder.embed_query(query)
        return self.store.search(
            qvec,
            doc_ids,
            top_k=top_k or settings.top_k,
            min_score=settings.min_relevance_score,
        )

    @staticmethod
    def _retrieval_query(question: str, history: list[dict] | None) -> str:
        """Short follow-ups ('what about the EMD?') borrow the previous user question."""
        if history and len(question.split()) <= 8:
            prev = [m["content"] for m in history if m.get("role") == "user"]
            if prev:
                return f"{prev[-1]} {question}"
        return question

    def answer(
        self,
        question: str,
        doc_ids: list[str],
        history: list[dict] | None = None,
        top_k: int | None = None,
    ) -> RAGAnswer:
        question = (question or "").strip()
        if not question:
            raise ValueError("Please enter a question.")
        if not doc_ids:
            raise ValueError("Please select at least one document first.")

        results = self.retrieve(self._retrieval_query(question, history), doc_ids, top_k)
        if not results:
            # No relevant chunk -> do not spend an API call or risk hallucination.
            return RAGAnswer(answer=NOT_FOUND_MESSAGE, sources=[], grounded=False)

        prompt = QA_USER.format(
            context=format_context(results),
            history=_format_history(history),
            question=question,
        )
        raw = self.llm.generate(prompt, system_instruction=QA_SYSTEM, temperature=0.1)

        if raw.strip().startswith(NOT_FOUND_TOKEN):
            return RAGAnswer(answer=NOT_FOUND_MESSAGE, sources=[], grounded=False)

        all_sources = [
            Source(
                doc_id=r.chunk.doc_id,
                filename=r.chunk.filename,
                page_number=r.chunk.page_number,
                excerpt=r.chunk.text[:_MAX_EXCERPT_CHARS],
                score=r.score,
                label=f"S{i}",
            )
            for i, r in enumerate(results, start=1)
        ]
        by_label = {s.label: s for s in all_sources}

        cited_labels = []
        for m in _CITE.finditer(raw):
            lab = f"S{m.group(1)}"
            if lab in by_label and lab not in cited_labels:
                cited_labels.append(lab)

        # Replace [S1] markers with human-readable (file, p.N) references.
        def _sub(m: re.Match) -> str:
            s = by_label.get(f"S{m.group(1)}")
            return f"(*{s.filename}*, p. {s.page_number})" if s else ""

        answer_text = _CITE.sub(_sub, raw).strip()
        # Only cited excerpts are shown as supporting sources; if the model cited
        # nothing, fall back to everything retrieved so the user can verify.
        sources = [by_label[l] for l in cited_labels] or all_sources
        return RAGAnswer(answer=answer_text, sources=sources, grounded=True)
