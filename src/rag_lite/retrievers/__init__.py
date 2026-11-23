"""Retriever registry: names, construction and option parsing."""
from __future__ import annotations

from collections.abc import Callable

from ..errors import ConfigError
from ..index import Index
from .base import Hit, Retriever, rank
from .bm25 import BM25Retriever
from .dense import DenseLiteRetriever
from .fuzzy import FuzzyRetriever
from .hybrid import HybridRetriever
from .tfidf import TfidfRetriever

__all__ = [
    "FUSION_MODES",
    "RETRIEVER_HELP",
    "RETRIEVER_NAMES",
    "BM25Retriever",
    "DenseLiteRetriever",
    "FuzzyRetriever",
    "Hit",
    "HybridRetriever",
    "Retriever",
    "TfidfRetriever",
    "build_retriever",
    "rank",
]

RETRIEVER_NAMES = ("bm25", "tfidf", "fuzzy", "dense-lite", "hybrid")
FUSION_MODES = ("rrf", "weighted")


def build_retriever(
    name: str,
    index: Index,
    *,
    k1: float = 1.2,
    b: float = 0.75,
    dims: int = 256,
    reduce: int = 64,
    seed: int = 7,
    fuzzy_threshold: float = 0.30,
    fusion: str = "rrf",
    weights: tuple[float, float] = (1.0, 1.0),
    hybrid_parts: tuple[str, str] = ("bm25", "dense-lite"),
) -> Retriever:
    """Construct a retriever by name, validating every knob eagerly."""
    if name == "bm25":
        return BM25Retriever(index, k1=k1, b=b)
    if name == "tfidf":
        return TfidfRetriever(index)
    if name == "fuzzy":
        return FuzzyRetriever(index, threshold=fuzzy_threshold)
    if name == "dense-lite":
        return DenseLiteRetriever(index, dims=dims, reduce=reduce, seed=seed)
    if name == "hybrid":
        if fusion not in FUSION_MODES:
            raise ConfigError(
                "unknown fusion " + repr(fusion) + " (choose from " + ", ".join(FUSION_MODES) + ")"
            )
        parts = []
        for part_name, weight in zip(hybrid_parts, weights, strict=False):
            if part_name == "hybrid":
                raise ConfigError("hybrid cannot contain itself")
            parts.append(
                (
                    build_retriever(
                        part_name,
                        index,
                        k1=k1,
                        b=b,
                        dims=dims,
                        reduce=reduce,
                        seed=seed,
                        fuzzy_threshold=fuzzy_threshold,
                    ),
                    float(weight),
                )
            )
        return HybridRetriever(index, parts, mode=fusion)
    raise ConfigError(
        "unknown retriever " + repr(name) + " (choose from " + ", ".join(RETRIEVER_NAMES) + ")"
    )


RETRIEVER_HELP: dict[str, str] = {
    "bm25": "Okapi BM25 (k1/b tunable)",
    "tfidf": "TF-IDF cosine, sublinear tf",
    "fuzzy": "character trigram Dice similarity",
    "dense-lite": "hashed random projection + SVD-lite",
    "hybrid": "RRF or weighted fusion of two retrievers",
}

FACTORY: Callable[..., Retriever] = build_retriever
