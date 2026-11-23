"""Inverted index construction, persistence and validation."""
from __future__ import annotations

import json

import pytest

from rag_lite.corpus import Doc, chunk_docs
from rag_lite.errors import IndexError
from rag_lite.index import INDEX_FILE, INDEX_VERSION, Index, build_index
from rag_lite.tokenize import DEFAULT_ANALYZER


def make_index(texts: list[str]):
    docs = [Doc(id="d" + str(i), title="T" + str(i), text=text) for i, text in enumerate(texts)]
    return build_index(chunk_docs(docs, strategy="fixed", size=512, overlap=0), DEFAULT_ANALYZER)


def test_index_counts_chunks_and_vocabulary() -> None:
    index = make_index(["refund window", "refund policy"])
    assert index.n_chunks == 2
    assert index.df["refund"] == 2
    assert index.df["window"] == 1
    assert index.vocab_size == 3


def test_lengths_and_average_length() -> None:
    index = make_index(["one two three", "one two"])
    assert index.length == [3, 2]
    assert index.avg_len == pytest.approx(2.5)


def test_postings_are_sorted_by_chunk() -> None:
    index = make_index(["refund", "refund", "refund"])
    assert [posting.chunk for posting in index.postings_for("refund")] == [0, 1, 2]


def test_idf_is_zero_for_unknown_terms() -> None:
    index = make_index(["refund window"])
    assert index.idf("notpresent") == 0.0
    assert index.idf("refund") > 0.0


def test_idf_decreases_as_document_frequency_grows() -> None:
    small = make_index(["refund a", "refund b"])
    large = make_index(["refund", "refund", "refund", "refund"])
    assert small.idf("refund") > large.idf("refund")


def test_save_and_load_roundtrip(tmp_path) -> None:
    index = make_index(["refund window", "billing cycle"])
    path = index.save(tmp_path / "idx")
    assert path.name == INDEX_FILE
    loaded = Index.load(tmp_path / "idx")
    assert loaded.n_chunks == index.n_chunks
    assert loaded.digest() == index.digest()
    assert loaded.df == index.df


def test_load_missing_index_is_actionable(tmp_path) -> None:
    with pytest.raises(IndexError) as excinfo:
        Index.load(tmp_path / "missing")
    assert "build-index" in str(excinfo.value)


def test_load_corrupt_json_is_reported(tmp_path) -> None:
    path = tmp_path / INDEX_FILE
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(IndexError) as excinfo:
        Index.load(path)
    assert "not readable" in str(excinfo.value)


def test_load_wrong_version_is_reported(tmp_path) -> None:
    index = make_index(["refund"])
    payload = index.to_dict()
    payload["version"] = INDEX_VERSION + 99
    path = tmp_path / INDEX_FILE
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(IndexError) as excinfo:
        Index.load(path)
    assert "version" in str(excinfo.value)


def test_empty_index_does_not_divide_by_zero() -> None:
    index = build_index([], DEFAULT_ANALYZER)
    assert index.avg_len == 0.0
    assert index.stats()["chunks"] == 0


def test_digest_changes_with_content() -> None:
    assert make_index(["alpha"]).digest() != make_index(["beta"]).digest()


def test_digest_is_stable_across_rebuilds() -> None:
    assert make_index(["alpha beta"]).digest() == make_index(["alpha beta"]).digest()


def test_metadata_is_preserved(tmp_path) -> None:
    docs = [Doc(id="a", title="A", text="refund")]
    chunks = chunk_docs(docs, strategy="markdown", size=512, overlap=0)
    index = build_index(chunks, DEFAULT_ANALYZER, meta={"chunker": "markdown"})
    loaded = Index.load(index.save(tmp_path / "idx"))
    assert loaded.meta["chunker"] == "markdown"
