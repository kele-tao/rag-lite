"""Metric maths, deduplication and percentile handling."""
from __future__ import annotations

import math

import pytest

from rag_lite.metrics import dcg, dedupe_docs, mean, percentile, score


class FakeHit:
    def __init__(self, doc_id: str) -> None:
        self.doc_id = doc_id


def test_dedupe_collapses_chunks_of_the_same_document() -> None:
    hits = [FakeHit("a"), FakeHit("a"), FakeHit("b"), FakeHit("a")]
    assert dedupe_docs(hits) == ["a", "b"]


def test_dedupe_respects_the_limit() -> None:
    hits = [FakeHit("a"), FakeHit("b"), FakeHit("c")]
    assert dedupe_docs(hits, limit=2) == ["a", "b"]


def test_perfect_ranking_scores_one() -> None:
    metrics = score(["a", "b"], ("a", "b"), k=2)
    assert metrics.recall == 1.0
    assert metrics.precision == 1.0
    assert metrics.mrr == 1.0
    assert metrics.ndcg == 1.0


def test_miss_scores_zero() -> None:
    metrics = score(["x", "y"], ("a",), k=2)
    assert metrics.recall == 0.0
    assert metrics.mrr == 0.0
    assert metrics.first_hit_rank is None


def test_mrr_uses_the_first_relevant_rank() -> None:
    assert score(["x", "a"], ("a",), k=5).mrr == pytest.approx(0.5)
    assert score(["x", "y", "a"], ("a",), k=5).mrr == pytest.approx(1 / 3)


def test_recall_is_over_gold_set_not_cutoff() -> None:
    assert score(["a"], ("a", "b"), k=5).recall == pytest.approx(0.5)


def test_precision_divides_by_k() -> None:
    assert score(["a", "b"], ("a",), k=4).precision == pytest.approx(0.25)


def test_ndcg_penalises_late_positions() -> None:
    early = score(["a", "x", "y"], ("a",), k=3).ndcg
    late = score(["x", "y", "a"], ("a",), k=3).ndcg
    assert early > late


def test_ndcg_handles_more_gold_than_cutoff() -> None:
    metrics = score(["a"], ("a", "b", "c"), k=1)
    assert 0.0 < metrics.ndcg <= 1.0


def test_dcg_of_ideal_is_monotonic() -> None:
    assert dcg([1.0, 1.0, 1.0]) > dcg([1.0, 1.0]) > dcg([1.0])


def test_empty_gold_is_zero_not_a_crash() -> None:
    metrics = score(["a"], (), k=3)
    assert metrics.recall == 0.0
    assert metrics.ndcg == 0.0


def test_mean_of_empty_is_zero() -> None:
    assert mean([]) == 0.0


def test_percentile_nearest_rank() -> None:
    values = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert percentile(values, 50) == 3.0
    assert percentile(values, 100) == 5.0
    assert percentile(values, 0) == 1.0


def test_percentile_of_empty_is_zero() -> None:
    assert percentile([], 95) == 0.0


def test_metrics_serialise_to_rounded_dict() -> None:
    payload = score(["a"], ("a",), k=1).as_dict()
    assert payload["recall"] == 1.0
    assert math.isclose(payload["ndcg"], 1.0)
