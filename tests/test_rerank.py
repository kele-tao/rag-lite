"""MMR, pseudo-relevance feedback and the proximity proxy."""
from __future__ import annotations

import pytest

from rag_lite.corpus import Doc, chunk_docs
from rag_lite.explain import apply_reranker, explain_query
from rag_lite.index import build_index
from rag_lite.rerank import MMRReranker, PRFReranker, ProximityReranker
from rag_lite.retrievers import build_retriever
from rag_lite.tokenize import DEFAULT_ANALYZER

TEXTS = [
    ("a", "Refund window: refunds are issued within 14 days of the charge."),
    ("b", "Refund policy: the refund window is 14 days for subscriptions."),
    ("c", "Refund timeline: a refund settles in three to five business days."),
    ("d", "Invoices: a late fee applies after 30 days past due."),
]


def build():
    docs = [Doc(id=doc_id, title=doc_id.upper(), text=text) for doc_id, text in TEXTS]
    return build_index(chunk_docs(docs, strategy="fixed", size=512, overlap=0), DEFAULT_ANALYZER)


def test_mmr_reduces_redundancy() -> None:
    index = build()
    hits = build_retriever("bm25", index).search("refund window", 4)
    diverse = MMRReranker(index, lam=0.3).rerank(hits, 3).hits
    assert len(diverse) == 3
    assert len({hit.doc_id for hit in diverse}) == 3


def test_mmr_lambda_one_is_pure_relevance() -> None:
    index = build()
    hits = build_retriever("bm25", index).search("refund window", 4)
    reranked = MMRReranker(index, lam=1.0).rerank(hits, 2).hits
    assert [hit.doc_id for hit in reranked] == [hit.doc_id for hit in hits[:2]]


def test_mmr_rejects_bad_lambda() -> None:
    with pytest.raises(ValueError):
        MMRReranker(build(), lam=1.5)


def test_mmr_on_empty_hits() -> None:
    result = MMRReranker(build()).rerank([], 5)
    assert result.hits == []


def test_prf_returns_expansion_terms() -> None:
    index = build()
    first = build_retriever("bm25", index)
    reranker = PRFReranker(index, first, expansion_terms=3)
    terms = reranker.expand("refund")
    assert terms
    assert all(isinstance(term, str) for term in terms)


def test_prf_bonus_can_reorder_hits() -> None:
    index = build()
    first = build_retriever("bm25", index)
    hits = first.search("refund", 4)
    result = PRFReranker(index, first, expansion_terms=4).rerank(hits, 4)
    assert len(result.hits) == len(hits)
    assert any("expansion" in hit.detail for hit in result.hits)


def test_proximity_is_higher_for_adjacent_terms() -> None:
    index = build()
    reranker = ProximityReranker(index)
    close = reranker.proximity(["refund", "window"], "refund window is 14 days")
    far = reranker.proximity(["refund", "window"], "refund " + "x " * 200 + "window")
    assert close > far


def test_proximity_is_zero_when_a_term_is_missing() -> None:
    assert ProximityReranker(build()).proximity(["refund", "zzz"], "refund window") == 0.0


def test_proximity_reports_its_components() -> None:
    index = build()
    hits = build_retriever("bm25", index).search("refund window", 3)
    result = ProximityReranker(index).rerank(hits, 3, query="refund window")
    assert all("coverage" in hit.detail for hit in result.hits)


def test_apply_reranker_dispatches_by_name() -> None:
    index = build()
    hits, notes = apply_reranker(index, "bm25", "refund window", 2, "mmr")
    assert hits
    assert notes


def test_apply_reranker_rejects_unknown_name() -> None:
    with pytest.raises(ValueError) as excinfo:
        apply_reranker(build(), "bm25", "refund", 2, "magic")
    assert "unknown reranker" in str(excinfo.value)


def test_explain_lists_term_contributions() -> None:
    index = build()
    explanations = explain_query(index, "refund window", k=2)
    assert explanations
    top = explanations[0]
    assert top.terms
    assert sum(term.contribution for term in top.terms) == pytest.approx(top.score, rel=1e-6)
    assert all(0.0 <= term.share <= 1.0 for term in top.terms)


def test_explain_flags_terms_absent_from_a_chunk() -> None:
    index = build()
    explanations = explain_query(index, "refund invoice", k=4)
    assert any(explanation.unmatched for explanation in explanations)


def test_explain_serialises() -> None:
    payload = explain_query(build(), "refund", k=1)[0].as_dict()
    assert payload["terms"][0]["term"] == "refund"
    assert "preview" in payload


def test_explain_rejects_empty_query() -> None:
    with pytest.raises(ValueError):
        explain_query(build(), "   ")


def test_reranker_names_are_exported() -> None:
    from rag_lite.rerank import RERANKER_HELP, RERANKER_NAMES

    assert set(RERANKER_NAMES) == {"mmr", "prf", "proximity"}
    assert set(RERANKER_HELP) == set(RERANKER_NAMES)
