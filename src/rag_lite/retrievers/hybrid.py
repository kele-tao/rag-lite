"""Hybrid fusion over any two (or more) retrievers.

Two fusion rules, both standard and both deterministic:

* RRF (reciprocal rank fusion): score = sum_r weight_r / (k + rank_r). It only
  uses ranks, so it is robust when the underlying score scales differ wildly
  (BM25 scores are unbounded, cosine is in [0, 1]).
* weighted: min-max normalises each retriever's scores inside the candidate
  pool, then takes a weighted sum.

The candidate pool is the union of the top "depth" hits of every retriever.
"""
from __future__ import annotations

from typing import Any

from ..index import Index
from .base import Hit, Retriever, rank

DEFAULT_DEPTH = 50
DEFAULT_RRF_K = 60


class HybridRetriever:
    name = "hybrid"

    def __init__(
        self,
        index: Index,
        parts: list[tuple[Retriever, float]],
        mode: str = "rrf",
        depth: int = DEFAULT_DEPTH,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        if not parts:
            raise ValueError("hybrid needs at least one component retriever")
        if mode not in {"rrf", "weighted"}:
            raise ValueError("fusion mode must be rrf or weighted")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self.index = index
        self.parts = parts
        self.mode = mode
        self.depth = depth
        self.rrf_k = rrf_k
        self.name = "hybrid-" + mode

    def _pool(self, query: str, k: int) -> dict[int, dict[str, Any]]:
        depth = max(self.depth, k)
        pool: dict[int, dict[str, Any]] = {}
        for order, (retriever, weight) in enumerate(self.parts):
            label = str(getattr(retriever, "name", order))
            for position, hit in enumerate(retriever.search(query, depth)):
                entry = pool.setdefault(
                    hit.chunk_index,
                    {"rrf": 0.0, "final": 0.0, "scores": {}, "hit": hit},
                )
                entry["rrf"] = float(entry["rrf"]) + weight / (self.rrf_k + position + 1)
                entry["scores"][label] = hit.score
                entry["hit"] = hit
        return pool

    def search_verbose(self, query: str, k: int) -> tuple[list[Hit], dict[str, Any]]:
        pool = self._pool(query, k)
        if not pool:
            return [], {"mode": self.mode, "candidates": 0, "components": []}
        labels = [str(getattr(retriever, "name", "part")) for retriever, _ in self.parts]
        if self.mode == "weighted":
            minima: dict[str, float] = {}
            maxima: dict[str, float] = {}
            for entry in pool.values():
                for label, score in entry["scores"].items():
                    minima[label] = min(minima.get(label, float("inf")), float(score))
                    maxima[label] = max(maxima.get(label, float("-inf")), float(score))
            for entry in pool.values():
                total = 0.0
                for (_retriever, weight), label in zip(self.parts, labels, strict=False):
                    raw = entry["scores"].get(label, None)
                    if raw is None:
                        continue
                    low, high = minima.get(label, 0.0), maxima.get(label, 0.0)
                    scaled = 0.0 if high - low <= 1e-12 else (float(raw) - low) / (high - low)
                    total += weight * scaled
                entry["final"] = total
        else:
            for entry in pool.values():
                entry["final"] = entry["rrf"]
        hits: list[Hit] = []
        for position, entry in sorted(pool.items()):
            base = entry["hit"]
            hits.append(
                Hit(
                    chunk_id=base.chunk_id,
                    doc_id=base.doc_id,
                    score=float(entry["final"]),
                    chunk_index=position,
                    text=base.text,
                    title=base.title,
                    heading=base.heading,
                    detail={
                        "components": {
                            label: round(float(value), 6)
                            for label, value in sorted(entry["scores"].items())
                        },
                        "rrf": round(float(entry["rrf"]), 6),
                    },
                )
            )
        ranked = rank(hits, k)
        summary = {
            "mode": self.mode,
            "candidates": len(pool),
            "components": [
                {"name": label, "weight": weight}
                for label, (_, weight) in zip(labels, self.parts, strict=False)
            ],
            "top": ranked[0].to_dict() if ranked else None,
        }
        return ranked, summary

    def search(self, query: str, k: int) -> list[Hit]:
        hits, _ = self.search_verbose(query, k)
        return hits
