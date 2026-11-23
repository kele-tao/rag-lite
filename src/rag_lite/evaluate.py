"""Evaluation harness: single-configuration scoring and the sweep leaderboard."""
from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from .corpus import Doc, Query, chunk_docs, validate_gold
from .errors import ConfigError, DatasetError
from .index import Index, build_index
from .metrics import EvalSummary, QueryMetrics, dedupe_docs, mean, percentile, score
from .retrievers import RETRIEVER_NAMES, build_retriever
from .tokenize import DEFAULT_ANALYZER

CHUNKER_NAMES = ("fixed", "sentence", "markdown", "recursive")
DEFAULT_KS = (1, 5, 10)
SWEEP_CHUNKERS = CHUNKER_NAMES
SWEEP_RETRIEVERS = ("bm25", "tfidf", "fuzzy", "dense-lite", "hybrid")


@dataclass
class EvalReport:
    """Result of evaluating one configuration across all queries and cutoffs."""

    summaries: list[EvalSummary]
    per_query: dict[int, list[QueryMetrics]]
    hits: dict[int, list[str]]
    config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "leaderboard": [s.row() for s in self.summaries],
            "per_query": {
                str(k): [m.as_dict() for m in rows] for k, rows in sorted(self.per_query.items())
            },
        }


def make_index(
    docs: Sequence[Doc],
    chunker: str = "fixed",
    size: int = 512,
    overlap: int = 64,
) -> Index:
    chunks = chunk_docs(docs, strategy=chunker, size=size, overlap=overlap)
    if not chunks:
        raise DatasetError("chunking produced no chunks - are the documents empty?")
    return build_index(
        chunks,
        DEFAULT_ANALYZER,
        meta={"chunker": chunker, "size": size, "overlap": overlap, "documents": len(docs)},
    )


def evaluate_config(
    index: Index,
    queries: Sequence[Query],
    retriever_name: str,
    ks: Sequence[int] = DEFAULT_KS,
    retriever_options: dict[str, Any] | None = None,
) -> EvalReport:
    """Score one retriever+index combination at every cutoff in one pass."""
    if not queries:
        raise ConfigError("no queries to evaluate")
    options = dict(retriever_options or {})
    retriever = build_retriever(retriever_name, index, **options)
    largest = max(ks)
    latencies: list[float] = []
    per_query: dict[int, list[QueryMetrics]] = {k: [] for k in ks}
    tops: dict[int, list[str]] = {k: [] for k in ks}
    for query in queries:
        start = time.perf_counter()
        hits = retriever.search(query.text, largest)
        latencies.append((time.perf_counter() - start) * 1000.0)
        ranked = dedupe_docs(hits)
        for k in ks:
            metrics = score(ranked, query.gold, k)
            per_query[k].append(
                QueryMetrics(
                    query_id=query.id,
                    recall=metrics.recall,
                    precision=metrics.precision,
                    mrr=metrics.mrr,
                    ndcg=metrics.ndcg,
                    first_hit_rank=metrics.first_hit_rank,
                    returned=metrics.returned,
                )
            )
    chunker = str(index.meta.get("chunker", "fixed"))
    index_bytes = index.size_bytes()
    summaries = []
    for k in ks:
        rows = per_query[k]
        summaries.append(
            EvalSummary(
                name=chunker + "+" + retriever_name,
                chunker=chunker,
                retriever=retriever_name,
                k=k,
                recall=mean([m.recall for m in rows]),
                precision=mean([m.precision for m in rows]),
                mrr=mean([m.mrr for m in rows]),
                ndcg=mean([m.ndcg for m in rows]),
                p50_ms=percentile(latencies, 50),
                p95_ms=percentile(latencies, 95),
                index_bytes=index_bytes,
                queries=len(queries),
            )
        )
    return EvalReport(
        summaries=summaries,
        per_query=per_query,
        hits=tops,
        config={
            "retriever": retriever_name,
            "chunker": chunker,
            "ks": list(ks),
            "queries": len(queries),
            "chunks": index.n_chunks,
            "options": options,
        },
    )


@dataclass
class SweepResult:
    """Every configuration's best-cutoff row plus the raw per-cutoff rows."""

    rows: list[EvalSummary]
    chunkers: tuple[str, ...]
    retrievers: tuple[str, ...]
    ks: tuple[int, ...]
    size: int
    overlap: int
    documents: int
    queries: int

    def ranked(self, k: int | None = None, metric: str = "ndcg") -> list[EvalSummary]:
        rows = [r for r in self.rows if k is None or r.k == k]
        return sorted(rows, key=lambda r: (-getattr(r, metric), r.chunker, r.retriever))

    def best(self, k: int = 5, metric: str = "ndcg") -> EvalSummary | None:
        ranked = self.ranked(k, metric)
        return ranked[0] if ranked else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunkers": list(self.chunkers),
            "retrievers": list(self.retrievers),
            "ks": list(self.ks),
            "size": self.size,
            "overlap": self.overlap,
            "documents": self.documents,
            "queries": self.queries,
            "rows": [r.row() for r in self.rows],
        }


def run_sweep(
    docs: Sequence[Doc],
    queries: Sequence[Query],
    chunkers: Iterable[str] = SWEEP_CHUNKERS,
    retrievers: Iterable[str] = SWEEP_RETRIEVERS,
    ks: Sequence[int] = DEFAULT_KS,
    size: int = 512,
    overlap: int = 64,
    retriever_options: dict[str, Any] | None = None,
) -> SweepResult:
    """Grid search over chunker x retriever, scoring at every cutoff.

    The same chunked index is reused across retrievers for a given chunker, so a
    full grid costs roughly one index build per chunker plus one query pass per
    retriever.
    """
    validate_gold(docs, queries)
    chunkers = tuple(chunkers)
    retrievers = tuple(retrievers)
    if not chunkers or not retrievers:
        raise ConfigError("sweep needs at least one chunker and one retriever")
    unknown = [r for r in retrievers if r not in RETRIEVER_NAMES]
    if unknown:
        raise ConfigError(
            "unknown retriever(s) in sweep: " + ", ".join(unknown)
            + " (choose from " + ", ".join(RETRIEVER_NAMES) + ")"
        )
    rows: list[EvalSummary] = []
    for chunker in chunkers:
        index = make_index(docs, chunker=chunker, size=size, overlap=overlap)
        for retriever in retrievers:
            report = evaluate_config(
                index, queries, retriever, ks=ks, retriever_options=retriever_options
            )
            rows.extend(report.summaries)
    return SweepResult(
        rows=rows,
        chunkers=chunkers,
        retrievers=retrievers,
        ks=tuple(ks),
        size=size,
        overlap=overlap,
        documents=len(docs),
        queries=len(queries),
    )
