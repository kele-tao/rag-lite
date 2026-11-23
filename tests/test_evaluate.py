"""Sweep orchestration, determinism and gate behaviour."""
from __future__ import annotations

import pytest

from rag_lite.corpus import Doc, Query
from rag_lite.errors import ConfigError, DatasetError
from rag_lite.evaluate import evaluate_config, make_index, run_sweep

DOCS = [
    Doc(id="refund", title="Refund", text="## Refund window\nRefunds are issued within 14 days."),
    Doc(id="invoice", title="Invoice", text="## Late fee\nA late fee applies after 30 days."),
    Doc(id="webhook", title="Webhook", text="## Retries\nWebhooks retry seven times."),
]

QUERIES = [
    Query(id="q1", text="refund window", gold=("refund",)),
    Query(id="q2", text="late fee", gold=("invoice",)),
    Query(id="q3", text="webhook retries", gold=("webhook",)),
]


def test_make_index_records_chunking_metadata() -> None:
    index = make_index(DOCS, chunker="markdown", size=256, overlap=32)
    assert index.meta["chunker"] == "markdown"
    assert index.meta["size"] == 256
    assert index.n_chunks >= 3


def test_evaluate_config_scores_every_cutoff() -> None:
    index = make_index(DOCS)
    report = evaluate_config(index, QUERIES, "bm25", ks=(1, 3))
    assert [summary.k for summary in report.summaries] == [1, 3]
    assert all(0.0 <= summary.recall <= 1.0 for summary in report.summaries)


def test_evaluate_config_is_deterministic() -> None:
    index = make_index(DOCS)
    first = evaluate_config(index, QUERIES, "bm25").to_dict()["leaderboard"]
    second = evaluate_config(index, QUERIES, "bm25").to_dict()["leaderboard"]
    for row in first + second:
        row.pop("p50_ms")
        row.pop("p95_ms")
    assert first == second


def test_sweep_covers_every_combination() -> None:
    sweep = run_sweep(DOCS, QUERIES, chunkers=("fixed", "markdown"), retrievers=("bm25", "tfidf"))
    assert len(sweep.rows) == 2 * 2 * 3
    assert {row.chunker for row in sweep.rows} == {"fixed", "markdown"}


def test_sweep_ranking_is_sorted() -> None:
    sweep = run_sweep(DOCS, QUERIES, chunkers=("fixed",), retrievers=("bm25", "tfidf"))
    ranked = sweep.ranked(k=3, metric="recall")
    assert [row.recall for row in ranked] == sorted(
        (row.recall for row in ranked), reverse=True
    )


def test_sweep_best_returns_the_top_row() -> None:
    sweep = run_sweep(DOCS, QUERIES, chunkers=("fixed",), retrievers=("bm25",), ks=(3,))
    best = sweep.best(k=3)
    assert best is not None
    assert best.retriever == "bm25"


def test_sweep_rejects_unknown_retriever() -> None:
    with pytest.raises(ConfigError) as excinfo:
        run_sweep(DOCS, QUERIES, retrievers=("magic",))
    assert "unknown retriever" in str(excinfo.value)


def test_sweep_requires_something_to_sweep() -> None:
    with pytest.raises(ConfigError):
        run_sweep(DOCS, QUERIES, chunkers=())


def test_sweep_validates_gold_ids() -> None:
    bad = [Query(id="q1", text="refund", gold=("ghost",))]
    with pytest.raises(DatasetError):
        run_sweep(DOCS, bad)


def test_evaluate_requires_queries() -> None:
    with pytest.raises(ConfigError):
        evaluate_config(make_index(DOCS), [], "bm25")


def test_sweep_serialises_to_json_safe_types() -> None:
    sweep = run_sweep(DOCS, QUERIES, chunkers=("fixed",), retrievers=("bm25",))
    payload = sweep.to_dict()
    assert payload["documents"] == 3
    assert isinstance(payload["rows"][0]["recall"], float)


def test_index_bytes_are_reported() -> None:
    index = make_index(DOCS)
    report = evaluate_config(index, QUERIES, "bm25", ks=(3,))
    assert report.summaries[0].index_bytes > 0
