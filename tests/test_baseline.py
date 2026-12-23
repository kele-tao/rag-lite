"""The regression gate: matching rules, tolerance, and actionable failures."""
from __future__ import annotations

import json

import pytest

from rag_lite.baseline import compare_with_baseline, load_baseline
from rag_lite.cli import main
from rag_lite.corpus import Doc, Query
from rag_lite.errors import ConfigError
from rag_lite.evaluate import run_sweep
from rag_lite.report import Palette, comparison_report

DOCS = [
    Doc(id="refund", title="Refund", text="## Refund window\nRefunds are issued within 14 days."),
    Doc(id="late", title="Late fee", text="## Late fee\nA late fee applies after 30 days."),
]
QUERIES = [
    Query(id="q1", text="refund window", gold=("refund",)),
    Query(id="q2", text="late fee", gold=("late",)),
]


def sweep(chunkers=("fixed",), retrievers=("bm25", "tfidf")):
    return run_sweep(DOCS, QUERIES, chunkers=chunkers, retrievers=retrievers)


def baseline_payload(result, **overrides):
    payload = result.to_dict()
    payload.update(overrides)
    return payload


def bump(payload, chunker, retriever, metric, amount, k=10):
    for row in payload["rows"]:
        if row["chunker"] == chunker and row["retriever"] == retriever and row["k"] == k:
            row[metric] = round(row[metric] + amount, 4)
    return payload


def test_identical_sweep_has_no_regression() -> None:
    result = sweep()
    comparison = compare_with_baseline(result, baseline_payload(result), max_drop=0.0)
    assert comparison.k == 10
    assert len(comparison.rows) == 2
    assert comparison.improved() == []
    assert comparison.regressions() == []
    assert comparison.unchanged() and len(comparison.unchanged()) == 2
    assert comparison.failed is False


def test_a_drop_beyond_tolerance_fails_the_gate() -> None:
    result = sweep()
    payload = bump(baseline_payload(result), "fixed", "bm25", "ndcg", 0.05)
    comparison = compare_with_baseline(result, payload, metric="ndcg", max_drop=0.01)
    assert comparison.failed is True
    regressions = comparison.regressions()
    assert len(regressions) == 1
    assert regressions[0].retriever == "bm25"
    assert regressions[0].delta == pytest.approx(-0.05, abs=1e-9)


def test_a_drop_inside_tolerance_does_not_fail() -> None:
    result = sweep()
    payload = bump(baseline_payload(result), "fixed", "bm25", "ndcg", 0.005)
    comparison = compare_with_baseline(result, payload, metric="ndcg", max_drop=0.01)
    assert comparison.failed is False
    assert comparison.regressions() == []
    assert len(comparison.moved()) == 1


def test_zero_tolerance_flags_any_drop_but_not_improvements() -> None:
    result = sweep()
    payload = bump(baseline_payload(result), "fixed", "bm25", "ndcg", 0.001)
    assert compare_with_baseline(result, payload, max_drop=0.0).failed is True
    better = bump(baseline_payload(result), "fixed", "bm25", "ndcg", -0.001)
    comparison = compare_with_baseline(result, better, max_drop=0.0)
    assert comparison.failed is False
    assert len(comparison.improved()) == 1


def test_added_and_removed_configurations_are_reported() -> None:
    result = sweep()
    payload = baseline_payload(result)
    payload["rows"] = [row for row in payload["rows"] if row["retriever"] != "tfidf"]
    payload["rows"].append(
        {
            "name": "fixed+ghost",
            "chunker": "fixed",
            "retriever": "ghost",
            "k": 10,
            "recall": 0.5,
            "precision": 0.5,
            "mrr": 0.5,
            "ndcg": 0.5,
            "p50_ms": 0.1,
            "p95_ms": 0.1,
            "index_bytes": 1,
            "queries": 2,
        }
    )
    comparison = compare_with_baseline(result, payload)
    assert comparison.added == ["fixed + tfidf"]
    assert comparison.removed == ["fixed + ghost"]
    assert len(comparison.rows) == 1


def test_metadata_mismatch_becomes_a_warning() -> None:
    result = sweep()
    payload = baseline_payload(result, queries=99, documents=7)
    comparison = compare_with_baseline(result, payload)
    joined = " | ".join(comparison.warnings)
    assert "queries 99 != current 2" in joined
    assert "documents 7 != current 2" in joined


def test_other_metrics_are_crossed_checked() -> None:
    result = sweep(("fixed", "sentence"))
    comparison = compare_with_baseline(result, baseline_payload(result), metric="recall", k=5)
    assert comparison.metric == "recall"
    assert comparison.k == 5
    assert len(comparison.rows) == 4
    assert comparison.failed is False


def test_baseline_without_the_cutoff_is_a_usage_error() -> None:
    result = sweep()
    payload = baseline_payload(result)
    payload["rows"] = [row for row in payload["rows"] if row["k"] == 1]
    with pytest.raises(ConfigError) as excinfo:
        compare_with_baseline(result, payload, k=10)
    assert "no ndcg rows at k=10" in str(excinfo.value)


def test_baseline_sharing_no_configuration_is_a_usage_error() -> None:
    result = sweep()
    payload = baseline_payload(result)
    for row in payload["rows"]:
        row["chunker"] = "other"
    with pytest.raises(ConfigError) as excinfo:
        compare_with_baseline(result, payload)
    assert "share no configuration" in str(excinfo.value)


def test_negative_tolerance_and_unknown_metric_are_rejected() -> None:
    result = sweep()
    with pytest.raises(ConfigError):
        compare_with_baseline(result, baseline_payload(result), max_drop=-0.1)
    with pytest.raises(ConfigError):
        compare_with_baseline(result, baseline_payload(result), metric="f1")


def test_unknown_cutoff_is_rejected() -> None:
    result = sweep()
    with pytest.raises(ConfigError):
        compare_with_baseline(result, baseline_payload(result), k=99)


def test_to_dict_exposes_the_gate_state() -> None:
    result = sweep()
    payload = bump(baseline_payload(result), "fixed", "bm25", "ndcg", 0.05)
    comparison = compare_with_baseline(result, payload, max_drop=0.01)
    data = comparison.to_dict()
    assert data["failed"] is True
    assert data["regressed"] == 1
    assert data["compared"] == 2
    assert data["rows"][0]["delta"] == round(data["rows"][0]["delta"], 4)


def test_load_baseline_rejects_bad_files(tmp_path) -> None:
    with pytest.raises(ConfigError) as missing:
        load_baseline(str(tmp_path / "nope.json"))
    assert "baseline file not found" in str(missing.value)
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError) as invalid:
        load_baseline(str(broken))
    assert "not valid JSON" in str(invalid.value)
    shape = tmp_path / "shape.json"
    shape.write_text(json.dumps({"chunkers": []}), encoding="utf-8")
    with pytest.raises(ConfigError) as wrong:
        load_baseline(str(shape))
    assert "rows" in str(wrong.value)


def test_load_baseline_accepts_a_json_out_file(tmp_path) -> None:
    target = tmp_path / "base.json"
    target.write_text(json.dumps(baseline_payload(sweep())), encoding="utf-8")
    payload = load_baseline(str(target))
    assert len(payload["rows"]) == 6


def test_comparison_report_quotes_both_sides() -> None:
    result = sweep()
    payload = bump(baseline_payload(result), "fixed", "bm25", "ndcg", 0.05)
    comparison = compare_with_baseline(result, payload, max_drop=0.01)
    text = comparison_report(comparison, Palette(False), label="regression check")
    assert "regression check" in text
    assert "regressed" in text
    assert "-0.0500" in text
    assert "gate failed" in text
    assert "\x1b[" not in text


def test_comparison_report_says_when_nothing_moved() -> None:
    result = sweep()
    comparison = compare_with_baseline(result, baseline_payload(result))
    text = comparison_report(comparison, Palette(False))
    assert "no configuration moved" in text
    assert "gate passed" in text


def test_comparison_report_lists_dropped_and_added_rows() -> None:
    result = sweep()
    payload = baseline_payload(result)
    payload["rows"] = [row for row in payload["rows"] if row["retriever"] != "tfidf"]
    comparison = compare_with_baseline(result, payload)
    text = comparison_report(comparison, Palette(False))
    assert "new since baseline: fixed + tfidf" in text


def _write(tmp_path, name, rows):
    path = tmp_path / name
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8"
    )
    return path


@pytest.fixture()
def corpus(tmp_path):
    docs = _write(
        tmp_path,
        "docs.jsonl",
        [
            {"id": "refund-window", "title": "Refund window", "text": "## Refund\n14 days to refund."},
            {"id": "late-fee", "title": "Late fee", "text": "## Late fee\nApplies after 30 days."},
        ],
    )
    queries = _write(
        tmp_path,
        "queries.jsonl",
        [
            {"id": "q1", "text": "refund window", "gold": ["refund-window"]},
            {"id": "q2", "text": "late fee", "gold": ["late-fee"]},
        ],
    )
    return docs, queries


def test_cli_baseline_round_trip_passes(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    base = tmp_path / "base.json"
    code = main(["evaluate", str(queries), "--sweep", "--json-out", str(base), "--color", "never"])
    assert code == 0
    capsys.readouterr()
    code = main(
        ["evaluate", str(queries), "--sweep", "--baseline", str(base), "--color", "never"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "gate passed" in out
    assert "no configuration moved" in out


def test_cli_baseline_regression_exits_one(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    base = tmp_path / "base.json"
    assert main(["evaluate", str(queries), "--sweep", "--json-out", str(base), "--color", "never"]) == 0
    payload = json.loads(base.read_text(encoding="utf-8"))
    bump(payload, "fixed", "bm25", "ndcg", 0.2)
    base.write_text(json.dumps(payload), encoding="utf-8")
    capsys.readouterr()
    code = main(["evaluate", str(queries), "--sweep", "--baseline", str(base), "--color", "never"])
    out = capsys.readouterr().out
    assert code == 1
    assert "gate failed" in out
    assert "regressed" in out


def test_cli_baseline_lands_in_json_output(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    base = tmp_path / "base.json"
    assert main(["evaluate", str(queries), "--sweep", "--json-out", str(base)]) == 0
    capsys.readouterr()
    code = main(
        ["evaluate", str(queries), "--sweep", "--baseline", str(base), "--json"]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["baseline"]["failed"] is False
    assert payload["baseline"]["compared"] == 20


def test_cli_baseline_missing_file_is_a_usage_error(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    code = main(["evaluate", str(queries), "--baseline", str(tmp_path / "gone.json")])
    err = capsys.readouterr().err
    assert code == 2
    assert "baseline file not found" in err


def test_cli_negative_max_drop_is_a_usage_error(tmp_path, corpus, capsys) -> None:
    _docs, queries = corpus
    base = tmp_path / "base.json"
    assert main(["evaluate", str(queries), "--json-out", str(base)]) == 0
    capsys.readouterr()
    code = main(
        ["evaluate", str(queries), "--baseline", str(base), "--max-drop", "-0.5"]
    )
    err = capsys.readouterr().err
    assert code == 2
    assert "max-drop" in err
