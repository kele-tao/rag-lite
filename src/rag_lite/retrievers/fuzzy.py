"""Character n-gram fuzzy retrieval.

Tokens are compared by their trigram sets (Dice coefficient), which survives
typos, casing noise and morphological variation that break exact term matching.
A trigram inverted index keeps this linear in the number of candidate chunks
instead of scanning the whole corpus for every query token.
"""
from __future__ import annotations

import re

from ..index import Index
from .base import Hit, rank

DEFAULT_THRESHOLD = 0.30
GRAM = 3
_WORD_RE = re.compile(r"[a-z0-9]+")


def trigrams(token: str) -> frozenset[str]:
    """Padded character trigrams of a token ('ref' -> {'#re', 'ref', 'ef#'})."""
    padded = "#" + token + "#"
    if len(padded) <= GRAM:
        return frozenset([padded])
    return frozenset(padded[i : i + GRAM] for i in range(len(padded) - GRAM + 1))


def dice(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    return (2.0 * len(left & right)) / (len(left) + len(right))


class FuzzyRetriever:
    name = "fuzzy"

    def __init__(self, index: Index, threshold: float = DEFAULT_THRESHOLD) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.index = index
        self.threshold = threshold
        self.tokens: list[dict[str, frozenset[str]]] = []
        self.inverted: dict[str, set[int]] = {}
        for position, chunk in enumerate(index.chunks):
            bag = {token: trigrams(token) for token in set(_WORD_RE.findall(chunk.index_text.lower()))}
            self.tokens.append(bag)
            for gram in {gram for grams in bag.values() for gram in grams}:
                self.inverted.setdefault(gram, set()).add(position)

    def candidates(self, tokens: list[str]) -> set[int]:
        """Chunk positions sharing at least one trigram with any query token."""
        found: set[int] = set()
        for token in tokens:
            for gram in trigrams(token):
                found |= self.inverted.get(gram, set())
        return found

    def similarity(self, query_tokens: list[str], position: int) -> tuple[float, list[str]]:
        """Query coverage of the chunk, plus the winning token pairs."""
        if not query_tokens:
            return 0.0, []
        corpus_tokens = self.tokens[position]
        if not corpus_tokens:
            return 0.0, []
        total = 0.0
        matched: list[str] = []
        for token in query_tokens:
            grams = trigrams(token)
            best = 0.0
            best_token = ""
            for candidate, candidate_grams in corpus_tokens.items():
                score = dice(grams, candidate_grams)
                if score > best:
                    best, best_token = score, candidate
            if best >= self.threshold:
                total += best
                matched.append(token + "~" + best_token)
        return total / len(query_tokens), matched[:6]

    def search(self, query: str, k: int) -> list[Hit]:
        tokens = self.index.analyzer.unique(query)
        hits = []
        for position in sorted(self.candidates(tokens)):
            score, matched = self.similarity(tokens, position)
            if score <= 0.0:
                continue
            meta = self.index.chunks[position]
            hits.append(
                Hit(
                    chunk_id=meta.id,
                    doc_id=meta.doc_id,
                    score=score,
                    chunk_index=position,
                    text=meta.text,
                    title=meta.title,
                    heading=meta.heading,
                    detail={"matched": matched},
                )
            )
        return rank(hits, k)
