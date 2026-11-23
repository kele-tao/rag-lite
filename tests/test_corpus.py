"""Dataset loading, validation and chunking."""
from __future__ import annotations

import json

import pytest

from rag_lite.chunkers import get_chunker
from rag_lite.corpus import Doc, chunk_docs, load_docs, load_queries, validate_gold
from rag_lite.errors import ConfigError, DatasetError, RagLiteError


def write_jsonl(path, rows):
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8"
    )
    return path


def test_load_docs_reads_fields(tmp_path) -> None:
    path = write_jsonl(
        tmp_path / "docs.jsonl",
        [{"id": "a", "title": "A", "text": "hello"}, {"id": "b", "text": "world"}],
    )
    docs = load_docs(path)
    assert [doc.id for doc in docs] == ["a", "b"]
    assert docs[1].title == "world"


def test_load_docs_tolerates_bom_and_blank_lines(tmp_path) -> None:
    path = tmp_path / "docs.jsonl"
    path.write_bytes(
        b"\xef\xbb\xbf" + b'{"id":"a","text":"one"}\n\n{"id":"b","text":"two"}\n'
    )
    assert len(load_docs(path)) == 2


def test_duplicate_doc_id_is_rejected_with_line_number(tmp_path) -> None:
    path = write_jsonl(
        tmp_path / "docs.jsonl", [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}]
    )
    with pytest.raises(DatasetError) as excinfo:
        load_docs(path)
    assert "duplicate document id" in str(excinfo.value)
    assert ":2:" in str(excinfo.value)


def test_malformed_json_reports_file_and_line(tmp_path) -> None:
    path = tmp_path / "docs.jsonl"
    path.write_text('{"id": "a", "text": "x"}\n{not json}\n', encoding="utf-8")
    with pytest.raises(DatasetError) as excinfo:
        load_docs(path)
    assert ":2:" in str(excinfo.value)
    assert "invalid JSON" in str(excinfo.value)


def test_missing_text_is_a_dataset_error(tmp_path) -> None:
    path = write_jsonl(tmp_path / "docs.jsonl", [{"id": "a", "text": "   "}])
    with pytest.raises(DatasetError) as excinfo:
        load_docs(path)
    assert "non-empty" in str(excinfo.value)


def test_non_object_line_is_rejected(tmp_path) -> None:
    path = tmp_path / "docs.jsonl"
    path.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(DatasetError) as excinfo:
        load_docs(path)
    assert "expected a JSON object" in str(excinfo.value)


def test_empty_file_is_a_dataset_error(tmp_path) -> None:
    path = tmp_path / "docs.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(DatasetError) as excinfo:
        load_docs(path)
    assert "no documents found" in str(excinfo.value)


def test_missing_file_is_a_friendly_error(tmp_path) -> None:
    with pytest.raises(RagLiteError) as excinfo:
        load_docs(tmp_path / "nope.jsonl")
    assert "file not found" in str(excinfo.value)


def test_load_queries_requires_gold(tmp_path) -> None:
    path = write_jsonl(tmp_path / "q.jsonl", [{"id": "q1", "text": "refund"}])
    with pytest.raises(DatasetError) as excinfo:
        load_queries(path)
    assert "gold" in str(excinfo.value)


def test_load_queries_accepts_query_alias(tmp_path) -> None:
    path = write_jsonl(
        tmp_path / "q.jsonl", [{"id": "q1", "query": "refund", "relevant": ["a"]}]
    )
    queries = load_queries(path)
    assert queries[0].text == "refund"
    assert queries[0].gold == ("a",)


def test_empty_gold_list_is_rejected(tmp_path) -> None:
    path = write_jsonl(tmp_path / "q.jsonl", [{"id": "q1", "text": "x", "gold": []}])
    with pytest.raises(DatasetError) as excinfo:
        load_queries(path)
    assert "empty" in str(excinfo.value)


def test_validate_gold_names_unknown_ids() -> None:
    docs = [Doc(id="a", title="A", text="x")]
    from rag_lite.corpus import Query

    queries = [Query(id="q1", text="x", gold=("a", "ghost"))]
    with pytest.raises(DatasetError) as excinfo:
        validate_gold(docs, queries)
    assert "ghost" in str(excinfo.value)


def make_doc(text: str) -> Doc:
    return Doc(id="d", title="D", text=text)


def test_fixed_chunker_splits_with_overlap() -> None:
    doc = make_doc(" ".join("word" + str(i) for i in range(200)))
    chunks = chunk_docs([doc], strategy="fixed", size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 100 for chunk in chunks)
    assert chunks[0].id == "d::0"


def test_sentence_chunker_keeps_sentences_whole() -> None:
    doc = make_doc("First sentence here. Second sentence here. Third one.")
    chunks = chunk_docs([doc], strategy="sentence", size=40, overlap=0)
    assert any("First sentence here." in chunk.text for chunk in chunks)


def test_markdown_chunker_attaches_headings() -> None:
    doc = make_doc("## Refunds\nRefunds take 3 days.\n## Billing\nBilling is monthly.")
    chunks = chunk_docs([doc], strategy="markdown", size=200, overlap=0)
    headings = [chunk.heading for chunk in chunks]
    assert headings == ["Refunds", "Billing"]
    assert "Refunds" in chunks[0].index_text


def test_recursive_chunker_respects_paragraphs() -> None:
    doc = make_doc("Para one is short.\n\nPara two is also short.")
    chunks = chunk_docs([doc], strategy="recursive", size=40, overlap=0)
    assert len(chunks) == 2


def test_single_chunk_keeps_document_id() -> None:
    doc = make_doc("short text")
    chunks = chunk_docs([doc], strategy="fixed", size=512, overlap=64)
    assert [chunk.id for chunk in chunks] == ["d"]


def test_unknown_chunker_is_a_config_error() -> None:
    with pytest.raises(ConfigError) as excinfo:
        get_chunker("nope")
    assert "unknown chunker" in str(excinfo.value)


def test_chunker_handles_unicode_and_emoji() -> None:
    doc = make_doc("退款政策 \U0001f600 works fine. " * 20)
    chunks = chunk_docs([doc], strategy="fixed", size=64, overlap=8)
    assert chunks
    assert all(chunk.text for chunk in chunks)


def test_overlap_larger_than_size_does_not_hang() -> None:
    doc = make_doc("word " * 100)
    chunks = chunk_docs([doc], strategy="fixed", size=50, overlap=80)
    assert all(len(chunk.text) <= 50 for chunk in chunks)


def test_empty_paragraphs_are_skipped() -> None:
    doc = make_doc("\n\n\n   \n\ncontent here\n\n\n")
    chunks = chunk_docs([doc], strategy="recursive", size=512, overlap=0)
    assert [chunk.text for chunk in chunks] == ["content here"]
