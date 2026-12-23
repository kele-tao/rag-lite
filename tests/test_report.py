"""Text and HTML renderers: alignment, determinism and offline output."""
from __future__ import annotations

import json

import pytest

from rag_lite.corpus import Doc, Query
from rag_lite.evaluate import run_sweep
from rag_lite.htmlreport import render_report, svg_bars
from rag_lite.report import (
    Palette,
    bar,
    heat_matrix,
    leaderboard,
    pad,
    table,
    visible_len,
)

DOCS = [
    Doc(id="refund", title="Refund", text="## Refund window\nRefunds are issued within 14 days."),
    Doc(id="late", title="Late fee", text="## Late fee\nA late fee applies after 30 days."),
]
QUERIES = [
    Query(id="q1", text="refund window", gold=("refund",)),
    Query(id="q2", text="late fee", gold=("late",)),
]


def small_sweep():
    return run_sweep(DOCS, QUERIES, chunkers=("fixed",), retrievers=("bm25", "tfidf"))


def test_visible_len_ignores_ansi() -> None:
    assert visible_len("\x1b[1mbold\x1b[0m") == 4


def test_pad_truncates_nothing_and_aligns() -> None:
    assert pad("ab", 5) == "ab   "
    assert pad("ab", 5, "right") == "   ab"


def test_bar_is_proportional() -> None:
    assert bar(0.0, 1.0, 10) == "." * 10
    assert bar(1.0, 1.0, 10) == "#" * 10
    assert bar(0.5, 1.0, 10)[:5] == "#####"


def test_bar_handles_zero_scale() -> None:
    assert bar(1.0, 0.0, 10) == ""


def test_table_aligns_columns() -> None:
    text = table(["a", "bb"], [["1", "2"]], palette=Palette(False))
    lines = text.splitlines()
    assert len(lines) == 3
    assert lines[0].index("bb") == lines[2].index("2", 2)


def test_palette_can_be_disabled() -> None:
    assert Palette(False).bold("x") == "x"
    assert "\x1b[" in Palette(True).bold("x")


def test_leaderboard_contains_header_and_rows() -> None:
    text = leaderboard(small_sweep(), Palette(False), k=5, metric="ndcg")
    assert "leaderboard" in text
    assert "retriever" in text
    assert "bm25" in text
    assert "\x1b[" not in text


def test_leaderboard_respects_top() -> None:
    text = leaderboard(small_sweep(), Palette(False), k=5, top=1)
    assert "top 1 of" in text


def test_leaderboard_marks_the_best_cell_when_colour_is_on() -> None:
    text = leaderboard(small_sweep(), Palette(True), k=5, metric="ndcg")
    assert "\x1b[1m\x1b[32m" in text


def test_leaderboard_marks_the_best_cell_only_when_colour_is_on() -> None:
    plain = leaderboard(small_sweep(), Palette(False), k=5, metric="ndcg")
    assert "best value per column is marked" in plain
    assert "\x1b[" not in plain


def test_heat_matrix_covers_every_chunker_and_retriever() -> None:
    sweep = small_sweep()
    text = heat_matrix(sweep, Palette(False), k=5, metric="ndcg")
    assert "chunker x retriever" in text
    assert "ndcg@5" in text
    for retriever in sweep.retrievers:
        assert retriever in text
    for chunker in sweep.chunkers:
        assert chunker in text


def test_heat_matrix_without_the_cutoff_is_empty() -> None:
    assert heat_matrix(small_sweep(), Palette(False), k=99) == ""


def test_html_report_is_self_contained() -> None:
    html = render_report(small_sweep(), k=3)
    assert html.startswith("<!doctype html>")
    assert "<svg" in html
    assert "http" not in html.split("</style>")[0]
    assert "<link" not in html
    assert "@import" not in html
    assert "<script src" not in html
    assert 'id="sweep-data"' in html


def test_html_report_embeds_the_measured_rows_as_json() -> None:
    sweep = small_sweep()
    html = render_report(sweep, k=5, metric="recall")
    raw = html.split('id="sweep-data">', 1)[1].split("</script>", 1)[0]
    payload = json.loads(raw)
    assert payload["default"] == {"metric": "recall", "k": 5}
    assert payload["meta"]["documents"] == 2
    assert payload["meta"]["queries"] == 2
    assert payload["meta"]["retrievers"] == ["bm25", "tfidf"]
    assert len(payload["rows"]) == len(sweep.rows)
    row = payload["rows"][0]
    assert set(row) == {
        "chunker", "retriever", "k", "recall", "precision", "mrr", "ndcg", "p50_ms", "p95_ms"
    }


def test_html_report_has_interactive_controls() -> None:
    html = render_report(small_sweep(), k=5)
    for metric in ("recall", "precision", "mrr", "ndcg"):
        assert 'data-metric="' + metric + '"' in html
    assert 'data-k="1"' in html and 'data-k="10"' in html
    assert 'id="f-chunker"' in html and 'id="f-retriever"' in html and 'id="f-query"' in html
    assert 'data-key="ndcg"' in html
    assert 'aria-pressed="true"' in html


def test_html_report_renders_a_heatmap_cell_per_configuration() -> None:
    sweep = small_sweep()
    html = render_report(sweep, k=5)
    heat = html.split('id="heat"', 1)[1].split('</div><h2>', 1)[0]
    cells = heat.count('class="hcell')
    assert cells == len(sweep.chunkers) * len(sweep.retrievers)
    assert "hcell hot" in heat


def test_html_report_escapes_content() -> None:
    sweep = small_sweep()
    for row in sweep.rows:
        row.chunker = "<script>alert(1)</script>"
    html = render_report(sweep, k=5, title="<b>x</b>")
    assert "&lt;script&gt;" in html
    assert "&lt;/script&gt;" in html
    assert "<script>alert(1)" not in html
    assert "</script><script>alert" not in html
    assert "<b>x</b>" not in html


def test_html_report_rejects_an_empty_sweep() -> None:
    sweep = small_sweep()
    sweep.rows = []
    with pytest.raises(ValueError):
        render_report(sweep, k=5)


def test_html_report_rejects_unknown_metric() -> None:
    with pytest.raises(ValueError):
        render_report(small_sweep(), metric="f1")


def test_svg_bars_scales_to_max() -> None:
    svg = svg_bars([("a", 1.0, 1.0), ("b", 0.5, 1.0)])
    assert svg.count("<rect") == 4
    assert 'fill="#22d3ee"' in svg


def test_svg_bars_of_nothing_is_empty() -> None:
    assert svg_bars([]) == ""


def test_html_renderer_is_a_pure_function_of_its_input() -> None:
    sweep = small_sweep()
    assert render_report(sweep, k=5) == render_report(sweep, k=5)


def test_html_metrics_are_reproducible_across_runs() -> None:
    def metrics() -> list[tuple[str, float, float]]:
        return [(row.chunker, row.retriever, row.ndcg) for row in small_sweep().rows]

    assert metrics() == metrics()
