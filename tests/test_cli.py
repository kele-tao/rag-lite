"""End-to-end CLI behaviour: exit codes, output shapes and error messages."""
from __future__ import annotations

import json

import pytest

from rag_lite.cli import main

DOCS = [
    {"id": "refund-window", "title": "Refund window", "text": "## Refund window\nRefunds are issued within 14 days of the charge."},
    {"id": "late-fee", "title": "Late fee", "text": "## Late fee\nA late fee applies after 30 days past due."},
    {"id": "webhook-retry", "title": "Webhook retries", "text": "## Retries\nWebhooks retry seven times before being disabled."},
]
QUERIES = [
    {"id": "q1", "text": "refund window", "gold": ["refund-window"]},
    {"id": "q2", "text": "late fee", "gold": ["late-fee"]},
    {"id": "q3", "text": "webhook retries", "gold": ["webhook-retry"]},
]


def write_jsonl(path, rows):
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8"
    )
    return path


@pytest.fixture()
def corpus(tmp_path):
    docs = write_jsonl(tmp_path / "docs.jsonl", DOCS)
    queries = write_jsonl(tmp_path / "queries.jsonl", QUERIES)
    return docs, queries


def run(capsys, *argv):
    capsys.readouterr()  # drop anything buffered by fixture setup
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_version_exits_zero(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0


def test_no_arguments_prints_describe(capsys) -> None:
    code, out, _ = run(capsys)
    assert code == 0
    assert "build-index" in out
    assert "bm25" in out
    assert "quick start" in out
    assert "rag-lite report" in out


def test_help_prints_runnable_examples(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["evaluate", "--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "examples:" in out
    assert "--baseline" in out
    assert "--max-drop" in out


def test_describe_colours_headings_on_a_tty(capsys, monkeypatch) -> None:
    monkeypatch.setenv("FORCE_COLOR", "1")
    code, out, _ = run(capsys)
    assert code == 0
    assert "\x1b[" in out
    assert "quick start" in out


def test_build_index_writes_a_file(tmp_path, corpus, capsys) -> None:
    docs, _ = corpus
    out_dir = tmp_path / "idx"
    code, out, _ = run(
        capsys, "build-index", str(docs), "--chunk", "markdown", "--out", str(out_dir), "--color", "never"
    )
    assert code == 0
    assert (out_dir / "index.json").exists()
    assert "indexed" in out


def test_build_index_json_is_machine_readable(tmp_path, corpus, capsys) -> None:
    docs, _ = corpus
    code, out, _ = run(
        capsys, "build-index", str(docs), "--out", str(tmp_path / "idx"), "--json"
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["documents"] == 3
    assert payload["chunks"] >= 3
    assert payload["vocabulary"] > 0


def test_build_index_rejects_a_missing_corpus(tmp_path, capsys) -> None:
    code, _, err = run(capsys, "build-index", str(tmp_path / "nope.jsonl"))
    assert code == 2
    assert "file not found" in err


def build_default(tmp_path, docs):
    code = main(["build-index", str(docs), "--out", str(tmp_path / "idx")])
    assert code == 0
    return code


def test_search_returns_ranked_hits(tmp_path, corpus, capsys) -> None:
    docs, _ = corpus
    build_default(tmp_path, docs)
    code, out, _ = run(
        capsys, "search", "refund window", "--index", str(tmp_path / "idx"), "--color", "never"
    )
    assert code == 0
    assert out.index("refund-window") < out.index("late-fee") if "late-fee" in out else True
    assert "hits" in out


def test_search_json_reports_scores(tmp_path, corpus, capsys) -> None:
    docs, _ = corpus
    build_default(tmp_path, docs)
    code, out, _ = run(
        capsys, "search", "refund window", "--index", str(tmp_path / "idx"), "--json"
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["retriever"] == "bm25"
    assert payload["hits"][0]["doc_id"] == "refund-window"


def test_search_require_hit_exits_one_on_no_match(tmp_path, corpus, capsys) -> None:
    docs, _ = corpus
    build_default(tmp_path, docs)
    code, _out, err = run(
        capsys,
        "search",
        "zzzznotpresent",
        "--index",
        str(tmp_path / "idx"),
        "--require-hit",
        "--color",
        "never",
    )
    assert code == 1
    assert "no hits" in err


def test_search_without_index_exits_two(tmp_path, capsys) -> None:
    code, _, err = run(capsys, "search", "refund", "--index", str(tmp_path / "missing"))
    assert code == 2
    assert "no index" in err


def test_search_with_reranker(tmp_path, corpus, capsys) -> None:
    docs, _ = corpus
    build_default(tmp_path, docs)
    code, out, _ = run(
        capsys,
        "search",
        "refund window",
        "--index",
        str(tmp_path / "idx"),
        "--rerank",
        "mmr",
        "--color",
        "never",
    )
    assert code == 0
    assert "rerank" in out


def test_every_retriever_works_from_the_cli(tmp_path, corpus, capsys) -> None:
    from rag_lite.retrievers import RETRIEVER_NAMES

    docs, _ = corpus
    build_default(tmp_path, docs)
    for name in RETRIEVER_NAMES:
        code, _out, _ = run(
            capsys, "search", "refund window", "--index", str(tmp_path / "idx"),
            "--retriever", name, "--color", "never",
        )
        assert code == 0, name


def test_why_shows_term_contributions(tmp_path, corpus, capsys) -> None:
    docs, _ = corpus
    build_default(tmp_path, docs)
    code, out, _ = run(
        capsys, "why", "refund window", "--index", str(tmp_path / "idx"), "--color", "never"
    )
    assert code == 0
    assert "contrib" in out
    assert "refund" in out


def test_why_json_lists_terms(tmp_path, corpus, capsys) -> None:
    docs, _ = corpus
    build_default(tmp_path, docs)
    code, out, _ = run(capsys, "why", "refund", "--index", str(tmp_path / "idx"), "--json")
    assert code == 0
    payload = json.loads(out)
    assert payload["chunks"][0]["terms"][0]["term"] == "refund"


def test_evaluate_without_sweep(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    code, out, _ = run(
        capsys, "evaluate", str(queries), "--color", "never"
    )
    assert code == 0
    assert "recall" in out


def test_evaluate_sweep_prints_a_leaderboard(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    code, out, _ = run(
        capsys, "evaluate", str(queries), "--sweep", "--color", "never", "--k", "1,3"
    )
    assert code == 0
    assert "leaderboard" in out
    assert "best recipe" in out
    assert "chunker x retriever" in out


def test_search_prints_a_relative_score_bar(tmp_path, corpus, capsys) -> None:
    docs, _ = corpus
    build_default(tmp_path, docs)
    code, out, _ = run(
        capsys, "search", "refund window", "--index", str(tmp_path / "idx"), "--color", "never"
    )
    assert code == 0
    score_lines = [line for line in out.splitlines() if "score=" in line]
    assert score_lines
    assert all("#" in line for line in score_lines)


def test_evaluate_json_exposes_every_configuration(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    code, out, _ = run(
        capsys, "evaluate", str(queries), "--sweep", "--json", "--k", "3"
    )
    assert code == 0
    payload = json.loads(out)
    assert len(payload["rows"]) == 20
    assert payload["queries"] == 3
    assert payload["best"]["retriever"] in {"bm25", "tfidf", "fuzzy", "dense-lite", "hybrid"}


def test_evaluate_fail_under_returns_exit_one(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    code, _, err = run(
        capsys,
        "evaluate",
        str(queries),
        "--retriever",
        "bm25",
        "--chunk",
        "fixed",
        "--fail-under",
        "1.01",
        "--color",
        "never",
    )
    assert code == 1
    assert "gate failed" in err


def test_evaluate_fail_under_passes_when_above(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    code, _, _ = run(
        capsys,
        "evaluate",
        str(queries),
        "--retriever",
        "bm25",
        "--chunk",
        "fixed",
        "--fail-under",
        "0.0",
        "--color",
        "never",
    )
    assert code == 0


def test_evaluate_writes_markdown_and_json(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    md = tmp_path / "board.md"
    js = tmp_path / "out.json"
    code, _, _ = run(
        capsys,
        "evaluate",
        str(queries),
        "--chunk",
        "fixed",
        "--retriever",
        "bm25",
        "--md",
        str(md),
        "--json-out",
        str(js),
        "--color",
        "never",
    )
    assert code == 0
    assert md.read_text(encoding="utf-8").startswith("# rag-lite leaderboard")
    assert json.loads(js.read_text(encoding="utf-8"))["queries"] == 3


def test_evaluate_rejects_unknown_chunker(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    code, _, err = run(capsys, "evaluate", str(queries), "--chunk", "magic")
    assert code == 2
    assert "unknown chunker" in err


def test_evaluate_rejects_bad_k(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    with pytest.raises(SystemExit) as excinfo:
        main(["evaluate", str(queries), "--k", "zero"])
    assert excinfo.value.code == 2


def test_evaluate_missing_docs_hint(tmp_path, capsys) -> None:
    (tmp_path / "q").mkdir()
    queries = write_jsonl(
        tmp_path / "q" / "queries.jsonl", [{"id": "q1", "text": "refund", "gold": ["a"]}]
    )
    code, _, err = run(capsys, "evaluate", str(queries))
    assert code == 2
    assert "--docs" in err


def test_report_writes_html(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    out = tmp_path / "report.html"
    code, out_text, _ = run(
        capsys,
        "report",
        str(queries),
        "--out",
        str(out),
        "--chunk",
        "fixed",
        "--retriever",
        "bm25",
        "--color",
        "never",
    )
    assert code == 0
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>")
    assert "<svg" in html
    assert "wrote" in out_text


def test_chunk_lists_boundaries(tmp_path, corpus, capsys) -> None:
    docs, _ = corpus
    code, out, _ = run(capsys, "chunk", str(docs), "--chunk", "markdown", "--top", "2", "--color", "never")
    assert code == 0
    assert "chunks" in out


def test_chunk_json_reports_every_chunk(tmp_path, corpus, capsys) -> None:
    docs, _ = corpus
    code, out, _ = run(capsys, "chunk", str(docs), "--chunk", "markdown", "--json")
    assert code == 0
    payload = json.loads(out)
    assert len(payload["chunks"]) == 3


def test_no_color_strips_ansi(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    code, out, _ = run(capsys, "evaluate", str(queries), "--color", "never")
    assert code == 0
    assert "\x1b[" not in out


def test_force_color_emits_ansi(tmp_path, corpus, capsys, monkeypatch) -> None:
    monkeypatch.setenv("FORCE_COLOR", "1")
    _docs, queries = corpus
    code, out, _ = run(capsys, "evaluate", str(queries))
    assert code == 0
    assert "\x1b[" in out


def test_unicode_query_is_handled(tmp_path, corpus, capsys) -> None:
    docs, _ = corpus
    build_default(tmp_path, docs)
    code, _out, _ = run(
        capsys, "search", "退款 政策 test", "--index", str(tmp_path / "idx"), "--color", "never"
    )
    assert code == 0
