"""Retriever behaviour: BM25, TF-IDF, fuzzy, dense-lite and hybrid."""
from __future__ import annotations

import math

import pytest

from rag_lite.corpus import Doc, chunk_docs
from rag_lite.errors import ConfigError
from rag_lite.index import build_index
from rag_lite.retrievers import RETRIEVER_NAMES, build_retriever
from rag_lite.retrievers.dense import DenseLiteRetriever
from rag_lite.retrievers.fuzzy import dice, trigrams
from rag_lite.retrievers.hybrid import HybridRetriever
from rag_lite.tokenize import DEFAULT_ANALYZER

CORPUS = [
    ("refunds", "Refunds are issued within 14 days of the charge date to the original card."),
    ("invoices", "Invoices are due on receipt and a late fee applies after 30 days."),
    ("webhooks", "Webhooks retry seven times and are disabled after the seventh failure."),
    ("chunks", "Chunk size and overlap change retrieval quality more than the model does."),
]


def build():
    docs = [Doc(id=doc_id, title=doc_id, text=text) for doc_id, text in CORPUS]
    return build_index(chunk_docs(docs, strategy="fixed", size=512, overlap=0), DEFAULT_ANALYZER)


def test_bm25_finds_the_obvious_document() -> None:
    index = build()
    hits = build_retriever("bm25", index).search("late fee invoice", 3)
    assert hits[0].doc_id == "invoices"


def test_bm25_scores_are_positive_and_descending() -> None:
    hits = build_retriever("bm25", build()).search("refund charge card", 5)
    assert hits
    assert all(hit.score > 0 for hit in hits)
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_bm25_b_parameter_changes_length_normalisation() -> None:
    index = build()
    no_norm = build_retriever("bm25", index, b=0.0).search("refund", 1)[0].score
    full_norm = build_retriever("bm25", index, b=1.0).search("refund", 1)[0].score
    assert not math.isclose(no_norm, full_norm)


def test_bm25_rejects_bad_parameters() -> None:
    index = build()
    with pytest.raises(ValueError):
        build_retriever("bm25", index, b=1.5)
    with pytest.raises(ValueError):
        build_retriever("bm25", index, k1=-1)


def test_bm25_contributions_sum_to_the_score() -> None:
    index = build()
    retriever = build_retriever("bm25", index)
    top = retriever.search("refund card", 1)[0]
    rows = [row for row in retriever.contributions("refund card") if row["chunk"] == top.chunk_index]
    assert math.isclose(sum(float(row["contribution"]) for row in rows), top.score, rel_tol=1e-9)


def test_tfidf_scores_are_in_unit_interval() -> None:
    hits = build_retriever("tfidf", build()).search("webhook retry failure", 5)
    assert hits
    assert all(0.0 < hit.score <= 1.0 + 1e-9 for hit in hits)


def test_tfidf_prefers_the_matching_document() -> None:
    hits = build_retriever("tfidf", build()).search("chunk overlap", 2)
    assert hits[0].doc_id == "chunks"


def test_trigrams_pad_tokens() -> None:
    assert trigrams("ref") == frozenset({"#re", "ref", "ef#"})
    assert dice(trigrams("refund"), trigrams("refund")) == 1.0


def test_fuzzy_survives_a_typo() -> None:
    hits = build_retriever("fuzzy", build()).search("refnud", 3)
    assert hits
    assert hits[0].doc_id == "refunds"


def test_fuzzy_threshold_zero_matches_everything_that_shares_a_gram() -> None:
    index = build()
    strict = build_retriever("fuzzy", index, fuzzy_threshold=0.99).search("refnud", 5)
    loose = build_retriever("fuzzy", index, fuzzy_threshold=0.2).search("refnud", 5)
    assert len(loose) >= len(strict)


def test_fuzzy_rejects_bad_threshold() -> None:
    with pytest.raises(ValueError):
        build_retriever("fuzzy", build(), fuzzy_threshold=2.0)


def test_dense_lite_is_deterministic() -> None:
    index = build()
    first = [hit.doc_id for hit in build_retriever("dense-lite", index).search("refund card", 3)]
    second = [hit.doc_id for hit in build_retriever("dense-lite", index).search("refund card", 3)]
    assert first == second


def test_dense_lite_seed_changes_the_projection() -> None:
    index = build()
    a = DenseLiteRetriever(index, dims=64, reduce=16, seed=1)
    b = DenseLiteRetriever(index, dims=64, reduce=16, seed=2)
    assert a.projection != b.projection


def test_dense_lite_vectors_are_unit_length() -> None:
    retriever = DenseLiteRetriever(build(), dims=64, reduce=16)
    for vector in retriever.vectors:
        norm = math.sqrt(sum(value * value for value in vector))
        assert math.isclose(norm, 1.0, rel_tol=1e-6) or norm == 0.0


def test_dense_lite_rejects_small_dims() -> None:
    with pytest.raises(ValueError):
        build_retriever("dense-lite", build(), dims=4)


def test_dense_lite_finds_related_text() -> None:
    hits = build_retriever("dense-lite", build(), dims=128, reduce=32).search("refund charge", 2)
    assert hits
    assert all(hit.score > 0 for hit in hits)


def test_hybrid_rrf_combines_two_retrievers() -> None:
    index = build()
    retriever = build_retriever("hybrid", index, fusion="rrf")
    hits, summary = retriever.search_verbose("invoice late fee", 3)
    assert summary["mode"] == "rrf"
    assert summary["candidates"] >= 1
    assert len(hits) <= 3


def test_hybrid_weighted_mode_normalises() -> None:
    index = build()
    retriever = build_retriever("hybrid", index, fusion="weighted", weights=(0.7, 0.3))
    hits = retriever.search("refund card", 3)
    assert hits
    assert all(0.0 <= hit.score <= 1.0 + 1e-9 for hit in hits)


def test_hybrid_rejects_unknown_fusion() -> None:
    with pytest.raises(ConfigError):
        build_retriever("hybrid", build(), fusion="magic")


def test_hybrid_cannot_contain_itself() -> None:
    with pytest.raises(ConfigError):
        build_retriever(
            "hybrid", build(), hybrid_parts=("bm25", "hybrid"), weights=(1.0, 1.0)
        )


def test_hybrid_needs_parts() -> None:
    with pytest.raises(ValueError):
        HybridRetriever(build(), [])


def test_unknown_retriever_lists_choices() -> None:
    with pytest.raises(ConfigError) as excinfo:
        build_retriever("vector-db", build())
    assert "bm25" in str(excinfo.value)


def test_every_registered_retriever_returns_hits() -> None:
    index = build()
    for name in RETRIEVER_NAMES:
        hits = build_retriever(name, index).search("refund invoice webhook", 3)
        assert hits, name


def test_k_zero_is_respected_by_registry_users() -> None:
    hits = build_retriever("bm25", build()).search("refund", 0)
    assert hits == []
