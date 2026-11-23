"""TF-IDF cosine similarity with sublinear term frequency.

weight(t, d) = (1 + log tf) * idf(t), vectors L2-normalised. Document norms are
precomputed once per index, so a query costs one pass over its own postings.
"""
from __future__ import annotations

import math

from ..index import Index
from .base import Hit, rank


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, index: Index) -> None:
        self.index = index
        self.idf_cache: dict[str, float] = {}
        norms = [0.0] * index.n_chunks
        for term, postings in index.postings.items():
            idf = self.idf(term)
            for posting in postings:
                weight = (1.0 + math.log(posting.tf)) * idf
                norms[posting.chunk] += weight * weight
        self.norms = [math.sqrt(n) or 1.0 for n in norms]

    def idf(self, term: str) -> float:
        cached = self.idf_cache.get(term)
        if cached is None:
            cached = self.index.idf(term)
            self.idf_cache[term] = cached
        return cached

    def search(self, query: str, k: int) -> list[Hit]:
        index = self.index
        qweights = {
            term: (1.0 + math.log(tf)) * self.idf(term)
            for term, tf in index.analyzer.bag(query).items()
            if self.idf(term)
        }
        qnorm = math.sqrt(sum(w * w for w in qweights.values())) or 1.0
        scores: dict[int, float] = {}
        for term, qweight in qweights.items():
            for posting in index.postings_for(term):
                weight = (1.0 + math.log(posting.tf)) * self.idf(term)
                scores[posting.chunk] = scores.get(posting.chunk, 0.0) + qweight * weight
        hits = []
        for chunk, dot in scores.items():
            meta = index.chunks[chunk]
            hits.append(
                Hit(
                    chunk_id=meta.id,
                    doc_id=meta.doc_id,
                    score=dot / (qnorm * self.norms[chunk]),
                    chunk_index=chunk,
                    text=meta.text,
                    title=meta.title,
                    heading=meta.heading,
                )
            )
        return rank(hits, k)
