"""Okapi BM25 over the inverted index, with per-term score contributions.

score(q, d) = sum_t IDF(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))
"""
from __future__ import annotations

from ..index import Index
from .base import Hit, rank

DEFAULT_K1 = 1.2
DEFAULT_B = 0.75


class BM25Retriever:
    name = "bm25"

    def __init__(self, index: Index, k1: float = DEFAULT_K1, b: float = DEFAULT_B) -> None:
        if k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1")
        self.index = index
        self.k1 = k1
        self.b = b
        self.avg_len = index.avg_len or 1.0

    def term_scores(self, term: str) -> dict[int, float]:
        index = self.index
        idf = index.idf(term)
        if idf == 0.0:
            return {}
        out: dict[int, float] = {}
        k1, b, avg_len = self.k1, self.b, self.avg_len
        for posting in index.postings_for(term):
            norm = 1.0 - b + b * (index.length[posting.chunk] / avg_len)
            out[posting.chunk] = idf * (posting.tf * (k1 + 1.0)) / (posting.tf + k1 * norm)
        return out

    def contributions(self, query: str) -> list[dict[str, object]]:
        """Every (term, chunk) score contribution, largest first, for the why command."""
        rows: list[dict[str, object]] = []
        for term in self.index.analyzer.unique(query):
            idf = self.index.idf(term)
            df = self.index.df.get(term, 0)
            for chunk, score in sorted(self.term_scores(term).items()):
                rows.append(
                    {
                        "term": term,
                        "chunk": chunk,
                        "tf": self.index.tf(term, chunk),
                        "df": df,
                        "idf": idf,
                        "contribution": score,
                        "dl": self.index.length[chunk],
                    }
                )
        rows.sort(key=lambda r: (-float(r["contribution"]), int(r["chunk"]), str(r["term"])))
        return rows

    def search(self, query: str, k: int) -> list[Hit]:
        index = self.index
        scores: dict[int, float] = {}
        for term in index.analyzer.unique(query):
            for chunk, score in self.term_scores(term).items():
                scores[chunk] = scores.get(chunk, 0.0) + score
        hits = []
        for chunk, score in scores.items():
            meta = index.chunks[chunk]
            hits.append(
                Hit(
                    chunk_id=meta.id,
                    doc_id=meta.doc_id,
                    score=score,
                    chunk_index=chunk,
                    text=meta.text,
                    title=meta.title,
                    heading=meta.heading,
                )
            )
        return rank(hits, k)
