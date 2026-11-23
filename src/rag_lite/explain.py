"""Explainability: per-term BM25 contributions for a query.

This is the answer to "why did this chunk rank first?", which every vector
database makes you guess at.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .index import Index
from .rerank import RERANKER_NAMES, MMRReranker, PRFReranker, ProximityReranker
from .retrievers import BM25Retriever, build_retriever
from .retrievers.base import Hit


@dataclass
class TermContribution:
    term: str
    tf: int
    df: int
    idf: float
    contribution: float
    share: float


@dataclass
class ChunkExplanation:
    chunk_id: str
    doc_id: str
    score: float
    title: str
    heading: str
    terms: list[TermContribution] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    preview: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "score": round(self.score, 6),
            "title": self.title,
            "heading": self.heading,
            "preview": self.preview,
            "terms": [
                {
                    "term": t.term,
                    "tf": t.tf,
                    "df": t.df,
                    "idf": round(t.idf, 4),
                    "contribution": round(t.contribution, 4),
                    "share": round(t.share, 4),
                }
                for t in self.terms
            ],
            "unmatched": self.unmatched,
        }


def explain_query(
    index: Index,
    query: str,
    k: int = 3,
    k1: float = 1.2,
    b: float = 0.75,
) -> list[ChunkExplanation]:
    """Break a BM25 ranking into additive per-term contributions."""
    if not query.strip():
        raise ValueError("query is empty")
    retriever = BM25Retriever(index, k1=k1, b=b)
    top = retriever.search(query, k)
    terms = index.analyzer.unique(query)
    out: list[ChunkExplanation] = []
    for hit in top:
        contributions = []
        total = hit.score or 1e-12
        matched: set[str] = set()
        for term in terms:
            tf = index.tf(term, hit.chunk_index)
            if tf == 0:
                continue
            matched.add(term)
            value = retriever.term_scores(term).get(hit.chunk_index, 0.0)
            contributions.append(
                TermContribution(
                    term=term,
                    tf=tf,
                    df=index.df.get(term, 0),
                    idf=index.idf(term),
                    contribution=value,
                    share=value / total,
                )
            )
        contributions.sort(key=lambda t: (-t.contribution, t.term))
        chunk = index.chunks[hit.chunk_index]
        preview = " ".join(chunk.text.split())
        while preview.startswith("#"):
            preview = preview.lstrip("#").lstrip()
        preview = preview[:220]
        out.append(
            ChunkExplanation(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                score=hit.score,
                title=chunk.title,
                heading=chunk.heading,
                terms=contributions,
                unmatched=[term for term in terms if term not in matched],
                preview=preview,
            )
        )
    return out


def apply_reranker(
    index: Index,
    first_stage_name: str,
    query: str,
    k: int,
    reranker: str,
    depth: int = 50,
    **options: Any,
) -> tuple[list[Hit], list[str]]:
    """Run a first stage and then one reranker over its candidate pool."""
    if reranker not in RERANKER_NAMES:
        raise ValueError(
            "unknown reranker " + repr(reranker) + " (choose from "
            + ", ".join(RERANKER_NAMES) + ")"
        )
    mmr_lambda = float(options.pop("mmr_lambda", 0.7))
    first_stage = build_retriever(first_stage_name, index, **options)
    pool = first_stage.search(query, max(depth, k))
    if reranker == "mmr":
        lam = mmr_lambda
        result = MMRReranker(index, lam=lam).rerank(pool, k)
    elif reranker == "prf":
        result = PRFReranker(index, first_stage).rerank(pool, k)
    else:
        result = ProximityReranker(index).rerank(pool, k, query=query)
    return result.hits, result.explanation
