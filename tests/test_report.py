"""Text and HTML renderers: alignment, determinism and offline output."""
from __future__ import annotations

import pytest

from rag_lite.corpus import Doc, Query
from rag_lite.evaluate import run_sweep
from rag_lite.htmlreport import render_report, svg_bars
from rag_lite.report import Palette, bar, leaderboard, pad, table, visible_len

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


def test_html_report_is_self_contained() -> None:
    html = render_report(small_sweep(), k=3)
    assert html.startswith("<!doctype html>")
    assert "<svg" in html
    assert "http" not in html.split("</style>")[0]
    assert "<script" not in html


def test_html_report_escapes_content() -> None:
    sweep = small_sweep()
    for row in sweep.rows:
        row.chunker = "<script>alert(1)</script>"
    html = render_report(sweep, k=5, title="<b>x</b>")
    assert "&lt;script&gt;" in html
    assert "<script>" not in html
    assert "<b>x</b>" not in html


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
