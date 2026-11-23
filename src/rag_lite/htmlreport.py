"""Self-contained HTML report with inline SVG bar charts.

No CDN, no JavaScript, no fonts to download: the file works offline and is
deterministic because every value comes from a measured SweepResult.
"""
from __future__ import annotations

import html as html_mod
from collections.abc import Sequence

from .evaluate import SweepResult

CSS = """
:root{--bg:#0b0f17;--panel:#121826;--line:#1f2937;--ink:#e5e7eb;--dim:#8b9bb4;
      --accent:#22d3ee;--good:#4ade80;--warn:#fbbf24;--bad:#ff5f5f}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
     font:14px/1.55 ui-monospace,SFMono-Regular,Consolas,monospace}
.wrap{max-width:1080px;margin:0 auto;padding:40px 28px 64px}
h1{font-size:26px;margin:0 0 4px;letter-spacing:-.4px}
h2{font-size:15px;text-transform:uppercase;letter-spacing:1.4px;color:var(--dim);
   margin:38px 0 14px;font-weight:600}
.sub{color:var(--dim);margin:0 0 26px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.card .label{color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:1px}
.card .value{font-size:26px;font-weight:700;margin-top:6px;line-height:1.15}
.card .value small{display:block;font-size:12px;color:var(--dim);font-weight:400;
                   margin-top:4px;letter-spacing:0}
table{width:100%;border-collapse:collapse;background:var(--panel);
      border:1px solid var(--line);border-radius:12px;overflow:hidden}
th,td{padding:9px 12px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-size:11px;text-transform:uppercase;letter-spacing:1px;color:var(--dim);
   background:#0e1420;font-weight:600}
tr:last-child td{border-bottom:none}
td.num,th.num{text-align:right}
tr.win td{background:rgba(34,211,238,.07)}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11px;
      border:1px solid var(--line);color:var(--dim)}
.bar{height:8px;border-radius:4px;background:#1b2434;overflow:hidden}
.bar>span{display:block;height:100%;background:linear-gradient(90deg,#0891b2,#22d3ee)}
.note{color:var(--dim);font-size:12px;margin-top:10px}
footer{margin-top:44px;color:var(--dim);font-size:12px;border-top:1px solid var(--line);padding-top:16px}
"""


def esc(value: object) -> str:
    return html_mod.escape(str(value), quote=True)


def svg_bars(
    rows: Sequence[tuple[str, float, float]], width: int = 720, height: int = 34
) -> str:
    """Horizontal SVG bars. rows = (label, value, max_value)."""
    if not rows:
        return ""
    label_w = 210
    bar_w = width - label_w - 70
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="' + str(width) + '" height="'
        + str(height * len(rows)) + '" role="img" aria-label="metric bars">'
    ]
    for index, (label, value, maximum) in enumerate(rows):
        top = index * height
        usable = bar_w if maximum <= 0 else max(0.0, min(1.0, value / maximum)) * bar_w
        parts.append(
            '<text x="0" y="' + str(top + 21) + '" fill="#8b9bb4" font-size="12" '
            'font-family="ui-monospace,Consolas,monospace">' + esc(label) + "</text>"
        )
        parts.append(
            '<rect x="' + str(label_w) + '" y="' + str(top + 10) + '" width="' + str(bar_w)
            + '" height="12" rx="6" fill="#1b2434"/>'
        )
        parts.append(
            '<rect x="' + str(label_w) + '" y="' + str(top + 10) + '" width="'
            + format(usable, ".2f") + '" height="12" rx="6" fill="#22d3ee"/>'
        )
        parts.append(
            '<text x="' + str(label_w + bar_w + 10) + '" y="' + str(top + 21)
            + '" fill="#e5e7eb" font-size="12" '
            'font-family="ui-monospace,Consolas,monospace">'
            + format(value, ".3f") + "</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def render_report(
    result: SweepResult,
    k: int = 5,
    metric: str = "ndcg",
    title: str = "rag-lite retrieval leaderboard",
) -> str:
    """Full HTML document; every number comes from the passed SweepResult."""
    if metric not in {"recall", "precision", "mrr", "ndcg"}:
        raise ValueError("unsupported metric " + repr(metric))
    if not any(row.k == k for row in result.rows):
        available = sorted({row.k for row in result.rows})
        if not available:
            raise ValueError("cannot render a report from an empty sweep")
        k = available[-1]
    ranked = result.ranked(k, metric)
    best = ranked[0]
    worst = ranked[-1]
    best_recall = max((row.recall for row in ranked), default=0.001) or 0.001
    best_ndcg = max((row.ndcg for row in ranked), default=0.001) or 0.001

    cards = [
        ("best " + metric + "@" + str(k), format(getattr(best, metric), ".3f"), best.chunker + " + " + best.retriever),
        ("configurations", str(len(result.rows)), str(len(result.chunkers)) + " chunkers x "
         + str(len(result.retrievers)) + " retrievers x " + str(len(result.ks)) + " cutoffs"),
        ("corpus", str(result.documents) + " docs", str(result.queries) + " gold queries"),
        ("median latency", format(best.p50_ms, ".2f") + " ms", "p95 " + format(best.p95_ms, ".2f") + " ms"),
        (
            "metric spread",
            format((getattr(best, metric) - getattr(worst, metric)) * 100, ".1f"),
            "points between best and worst",
        ),
    ]
    card_html = "".join(
        '<div class="card"><div class="label">' + esc(label) + '</div><div class="value">'
        + esc(value) + '<small> ' + esc(sub) + "</small></div></div>"
        for label, value, sub in cards
    )

    top_rows = ranked[:10]
    table_rows = []
    for position, row in enumerate(top_rows, 1):
        klass = ' class="win"' if position == 1 else ""
        table_rows.append(
            "<tr" + klass + "><td>" + str(position) + "</td><td>" + esc(row.chunker)
            + "</td><td>" + esc(row.retriever) + "</td><td class=\"num\">" + str(row.k)
            + "</td><td class=\"num\">" + format(row.recall, ".3f")
            + "</td><td class=\"num\">" + format(row.precision, ".3f")
            + "</td><td class=\"num\">" + format(row.mrr, ".3f")
            + "</td><td class=\"num\">" + format(row.ndcg, ".3f")
            + "</td><td class=\"num\">" + format(row.p50_ms, ".2f")
            + "</td><td class=\"num\">" + format(row.p95_ms, ".2f")
            + "</td><td>" + '<div class="bar"><span style="width:'
            + format(100.0 * row.recall / best_recall, ".2f") + '%"></span></div></td></tr>'
        )
    table = (
        "<table><thead><tr><th>#</th><th>chunker</th><th>retriever</th><th class=\"num\">k</th>"
        "<th class=\"num\">recall</th><th class=\"num\">precision</th><th class=\"num\">mrr</th>"
        "<th class=\"num\">ndcg</th><th class=\"num\">p50 ms</th><th class=\"num\">p95 ms</th>"
        "<th>recall</th></tr></thead><tbody>" + "".join(table_rows) + "</tbody></table>"
    )

    bars = svg_bars(
        [(row.chunker + "/" + row.retriever, row.ndcg, best_ndcg) for row in ranked[:12]]
    )

    return (
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>" + esc(title) + "</title><style>" + CSS + "</style></head><body><div class=\"wrap\">"
        "<h1>" + esc(title) + "</h1>"
        "<p class=\"sub\">Generated by <code>rag-lite report</code> from a real sweep over "
        + esc(result.documents) + " documents and " + esc(result.queries) + " queries at chunk size "
        + esc(result.size) + "/" + esc(result.overlap) + ". Metric: " + esc(metric) + "@"
        + esc(k) + ".</p>"
        '<div class="cards">' + card_html + "</div>"
        "<h2>Leaderboard (top " + str(len(top_rows)) + " of " + str(len(ranked)) + ")</h2>"
        + table
        + "<h2>nDCG@" + esc(k) + " by recipe</h2>" + bars
        + "<p class=\"note\">Gold ids are documents; a document is credited at the rank of its best "
        "chunk and duplicate chunks of the same document are collapsed, so a single document cannot "
        "occupy several slots.</p>"
        "<footer>rag-lite - deterministic, offline retrieval evaluation. "
        "No model weights, no network calls, no sampling.</footer>"
        "</div></body></html>\n"
    )
