"""Retrieval metrics, computed from document-level rankings.

Gold ids refer to documents, but retrieval happens over chunks. A document is
credited at the rank of its *best* chunk, and duplicate chunks of the same
document are collapsed so a single document cannot occupy five slots.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

METRIC_NAMES = ("recall", "precision", "mrr", "ndcg")


@dataclass(frozen=True)
class QueryMetrics:
    query_id: str
    recall: float
    precision: float
    mrr: float
    ndcg: float
    first_hit_rank: int | None
    returned: int

    def as_dict(self) -> dict[str, object]:
        return {
            "query": self.query_id,
            "recall": round(self.recall, 4),
            "precision": round(self.precision, 4),
            "mrr": round(self.mrr, 4),
            "ndcg": round(self.ndcg, 4),
            "first_hit_rank": self.first_hit_rank,
            "returned": self.returned,
        }


def dedupe_docs(hits, limit: int = 0) -> list[str]:
    """Collapse a chunk ranking into a document ranking, best chunk first."""
    order: list[str] = []
    seen: set[str] = set()
    for hit in hits:
        if hit.doc_id in seen:
            continue
        seen.add(hit.doc_id)
        order.append(hit.doc_id)
        if limit and len(order) >= limit:
            break
    return order


def dcg(gains: list[float]) -> float:
    return sum(gain / math.log2(position + 2) for position, gain in enumerate(gains))


def score(ranked_docs: list[str], gold: tuple[str, ...], k: int) -> QueryMetrics:
    gold_set = set(gold)
    top = ranked_docs[:k]
    relevant = [1.0 if doc in gold_set else 0.0 for doc in top]
    hits = int(sum(relevant))
    recall = hits / len(gold_set) if gold_set else 0.0
    precision = hits / k if k else 0.0
    first = next((i + 1 for i, rel in enumerate(relevant) if rel), None)
    mrr = 1.0 / first if first else 0.0
    ideal = [1.0] * min(len(gold_set), k)
    idcg = dcg(ideal)
    ndcg = (dcg(relevant) / idcg) if idcg else 0.0
    return QueryMetrics(
        query_id="",
        recall=recall,
        precision=precision,
        mrr=mrr,
        ndcg=ndcg,
        first_hit_rank=first,
        returned=len(top),
    )


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile, no interpolation surprises, and never empty-crashes."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return ordered[rank]


@dataclass
class EvalSummary:
    """Aggregated metrics for one configuration at one cutoff."""

    name: str
    chunker: str
    retriever: str
    k: int
    recall: float
    precision: float
    mrr: float
    ndcg: float
    p50_ms: float
    p95_ms: float
    index_bytes: int
    queries: int

    def row(self) -> dict[str, object]:
        return {
            "name": self.name,
            "chunker": self.chunker,
            "retriever": self.retriever,
            "k": self.k,
            "recall": round(self.recall, 4),
            "precision": round(self.precision, 4),
            "mrr": round(self.mrr, 4),
            "ndcg": round(self.ndcg, 4),
            "p50_ms": round(self.p50_ms, 3),
            "p95_ms": round(self.p95_ms, 3),
            "index_bytes": self.index_bytes,
            "queries": self.queries,
        }
