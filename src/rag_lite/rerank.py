"""Rerankers that need no model weights: MMR, pseudo-relevance feedback and a
lexical cross-encoder proxy.

Reranking is a second pass over the top N candidates from a first-stage
retriever. Each reranker is deterministic and explains its own scores.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .index import Index
from .retrievers.base import Hit

DEFAULT_MMR_LAMBDA = 0.7
DEFAULT_RERANK_DEPTH = 50


def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(value * right.get(term, 0.0) for term, value in left.items())
    left_norm = math.sqrt(sum(v * v for v in left.values()))
    right_norm = math.sqrt(sum(v * v for v in right.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


@dataclass(frozen=True)
class RerankResult:
    hits: list[Hit]
    explanation: list[str]


class MMRReranker:
    """Maximal Marginal Relevance: trade relevance against redundancy.

    MMR = lambda * relevance - (1 - lambda) * max_similarity_to_selected
    Relevance is the first-stage score normalised to [0, 1] inside the pool.
    """

    name = "mmr"

    def __init__(self, index: Index, lam: float = DEFAULT_MMR_LAMBDA) -> None:
        if not 0.0 <= lam <= 1.0:
            raise ValueError("lambda must be between 0 and 1")
        self.index = index
        self.lam = lam
        self.vectors = [self._vector(chunk.index_text) for chunk in index.chunks]

    def _vector(self, text: str) -> dict[str, float]:
        return {
            term: 1.0 + math.log(tf) for term, tf in self.index.analyzer.bag(text).items()
        }

    def rerank(self, hits: list[Hit], k: int) -> RerankResult:
        if not hits:
            return RerankResult([], [])
        top = max(hit.score for hit in hits)
        low = min(hit.score for hit in hits)
        span = (top - low) or 1.0
        relevance = {hit.chunk_id: (hit.score - low) / span for hit in hits}
        selected: list[Hit] = []
        remaining = list(hits)
        while remaining and len(selected) < k:
            best: Hit | None = None
            best_score = -math.inf
            for hit in remaining:
                vec = self.vectors[hit.chunk_index]
                redundancy = 0.0
                for chosen in selected:
                    redundancy = max(redundancy, _cosine(vec, self.vectors[chosen.chunk_index]))
                mmr = self.lam * relevance[hit.chunk_id] - (1.0 - self.lam) * redundancy
                if mmr > best_score or (
                    mmr == best_score and best is not None and hit.chunk_id < best.chunk_id
                ):
                    best, best_score = hit, mmr
            if best is None:
                break
            selected.append(
                Hit(
                    chunk_id=best.chunk_id,
                    doc_id=best.doc_id,
                    score=best_score,
                    chunk_index=best.chunk_index,
                    text=best.text,
                    title=best.title,
                    heading=best.heading,
                    detail={"first_stage": round(best.score, 6), "mmr": round(best_score, 6)},
                )
            )
            remaining.remove(best)
        return RerankResult(selected, ["MMR lambda=" + str(self.lam)])


class PRFReranker:
    """Pseudo-relevance feedback: expand the query with terms from the top hits.

    Robertson/Sparck-Jones style: the top feedback_docs hits are assumed
    relevant and the best expansion_terms terms by discounted tf * idf are added
    to the score with a small weight.
    """

    name = "prf"

    def __init__(
        self,
        index: Index,
        first_stage: Any,
        feedback_docs: int = 3,
        expansion_terms: int = 5,
        weight: float = 0.5,
    ) -> None:
        self.index = index
        self.first_stage = first_stage
        self.feedback_docs = feedback_docs
        self.expansion_terms = expansion_terms
        self.weight = weight

    def expand(self, query: str) -> list[str]:
        seed_hits = self.first_stage.search(query, self.feedback_docs)
        return self.expand_from_hits(seed_hits)

    def expand_from_hits(self, hits: list[Hit]) -> list[str]:
        """Terms repeated across the top hits, weighted by discounted tf * idf."""
        counts: dict[str, float] = {}
        for position, hit in enumerate(hits[: self.feedback_docs]):
            discount = 1.0 / (1.0 + position)
            for term, tf in self.index.analyzer.bag(hit.text).items():
                if self.index.idf(term) <= 0.0:
                    continue
                counts[term] = counts.get(term, 0.0) + discount * (1.0 + math.log(tf))
        scored = [(term, value * self.index.idf(term)) for term, value in counts.items()]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return [term for term, _ in scored[: self.expansion_terms]]

    def rerank(self, hits: list[Hit], k: int) -> RerankResult:
        terms = self.expand_from_hits(hits)
        if not terms:
            return RerankResult(hits[:k], ["PRF: no expansion terms found"])
        rescored = []
        for hit in hits:
            bag = self.index.analyzer.bag(hit.text)
            bonus = sum(
                self.weight * (1.0 + math.log(bag[term])) * self.index.idf(term)
                for term in terms
                if bag.get(term)
            )
            rescored.append(
                Hit(
                    chunk_id=hit.chunk_id,
                    doc_id=hit.doc_id,
                    score=hit.score + bonus,
                    chunk_index=hit.chunk_index,
                    text=hit.text,
                    title=hit.title,
                    heading=hit.heading,
                    detail={"expansion": terms, "bonus": round(bonus, 6)},
                )
            )
        rescored.sort(key=lambda h: (-h.score, h.chunk_id))
        return RerankResult(rescored[:k], ["PRF expansion: " + ", ".join(terms)])


class ProximityReranker:
    """LLM-free cross-encoder proxy.

    A real cross-encoder reads query and passage jointly. Without weights the
    cheapest honest approximation is to score the interaction:

        score = alpha * term_coverage
              + beta  * proximity (distance between query terms in the passage)
              + gamma * heading_match

    All three components are reported per hit so users can see why it moved.
    """

    name = "proximity"

    def __init__(
        self, index: Index, alpha: float = 0.55, beta: float = 0.30, gamma: float = 0.15
    ) -> None:
        if min(alpha, beta, gamma) < 0.0:
            raise ValueError("weights must be non-negative")
        self.index = index
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def proximity(self, terms: list[str], text: str) -> float:
        """1.0 when query terms are adjacent, decaying with the best window size."""
        if not terms:
            return 0.0
        lowered = text.lower()
        positions: dict[str, list[int]] = {}
        for term in terms:
            found = []
            start = lowered.find(term)
            while start != -1:
                found.append(start)
                start = lowered.find(term, start + 1)
            if not found:
                return 0.0
            positions[term] = found
        best = 10_000
        for anchor in positions[terms[0]]:
            window = 0
            for term in terms[1:]:
                nearest = min(positions[term], key=lambda p: abs(p - anchor))
                window = max(window, abs(nearest - anchor))
            best = min(best, window)
        return 1.0 / (1.0 + best / 40.0)

    def rerank(self, hits: list[Hit], k: int, query: str = "") -> RerankResult:
        terms = self.index.analyzer.unique(query)
        term_set = set(terms)
        rescored = []
        for hit in hits:
            bag = self.index.analyzer.bag(hit.text)
            coverage = (sum(1 for term in terms if bag.get(term)) / len(terms)) if terms else 0.0
            prox = self.proximity(terms, hit.text)
            heading_terms = set(self.index.analyzer.tokens(hit.heading)) if hit.heading else set()
            heading_hit = (len(heading_terms & term_set) / len(terms)) if terms else 0.0
            blended = self.alpha * coverage + self.beta * prox + self.gamma * heading_hit
            rescored.append(
                Hit(
                    chunk_id=hit.chunk_id,
                    doc_id=hit.doc_id,
                    score=hit.score + blended,
                    chunk_index=hit.chunk_index,
                    text=hit.text,
                    title=hit.title,
                    heading=hit.heading,
                    detail={
                        "coverage": round(coverage, 4),
                        "proximity": round(prox, 4),
                        "heading_match": round(heading_hit, 4),
                        "blend": round(blended, 4),
                    },
                )
            )
        rescored.sort(key=lambda h: (-h.score, h.chunk_id))
        return RerankResult(
            rescored[:k],
            ["proximity proxy alpha/beta/gamma", str(self.alpha), str(self.beta), str(self.gamma)],
        )


RERANKER_NAMES = ("mmr", "prf", "proximity")

RERANKER_HELP: dict[str, str] = {
    "mmr": "maximal marginal relevance (diversity)",
    "prf": "pseudo-relevance feedback (query expansion)",
    "proximity": "term coverage + proximity + heading match",
}
