"""rag-lite: measure retrieval quality instead of guessing.

Library use::

    from rag_lite import load_docs, load_queries, run_sweep

    docs = load_docs("examples/docs.jsonl")
    queries = load_queries("examples/queries.jsonl")
    sweep = run_sweep(docs, queries)
    print(sweep.best(k=5).ndcg)
"""
from __future__ import annotations

from .baseline import BaselineComparison, compare_with_baseline, load_baseline
from .corpus import Doc, Query, chunk_docs, load_docs, load_queries, validate_gold
from .errors import ConfigError, DatasetError, RagLiteError
from .evaluate import EvalReport, SweepResult, evaluate_config, make_index, run_sweep
from .index import Index, build_index
from .metrics import EvalSummary, QueryMetrics, dedupe_docs, percentile, score
from .rerank import MMRReranker, PRFReranker, ProximityReranker
from .retrievers import build_retriever
from .tokenize import DEFAULT_ANALYZER, Analyzer

__version__ = "1.1.0"

__all__ = [
    "DEFAULT_ANALYZER",
    "Analyzer",
    "BaselineComparison",
    "ConfigError",
    "DatasetError",
    "Doc",
    "EvalReport",
    "EvalSummary",
    "Index",
    "MMRReranker",
    "PRFReranker",
    "ProximityReranker",
    "Query",
    "QueryMetrics",
    "RagLiteError",
    "SweepResult",
    "__version__",
    "build_index",
    "build_retriever",
    "chunk_docs",
    "compare_with_baseline",
    "dedupe_docs",
    "evaluate_config",
    "load_baseline",
    "load_docs",
    "load_queries",
    "make_index",
    "percentile",
    "run_sweep",
    "score",
    "validate_gold",
]
