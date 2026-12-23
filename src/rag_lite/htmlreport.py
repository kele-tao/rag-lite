"""Self-contained HTML report: inline CSS, inline SVG charts, one small inline script.

No CDN, no fonts to download, no remote requests: the file opens from a USB
stick on an air-gapped machine. The page renders completely from server-side
HTML, and the inline script adds client-side interactivity (metric/cutoff
switching, column sorting, filtering) over the same data embedded as JSON, so
every number on screen comes from a measured SweepResult.
"""
from __future__ import annotations

import html as html_mod
import json
from collections.abc import Sequence
from typing import Any

from .evaluate import SweepResult

METRICS = ("recall", "precision", "mrr", "ndcg")

CSS = """
:root{
  --bg:#070b12;--panel:#0d1422;--panel-2:#111a2c;--line:#1c2740;--line-2:#27365a;
  --ink:#e8eefb;--dim:#92a4bf;--faint:#62738f;
  --accent:#22d3ee;--accent-2:#38bdf8;--good:#34d399;--warn:#fbbf24;--bad:#fb7185;
  --mono:ui-monospace,SFMono-Regular,"JetBrains Mono",Menlo,Consolas,"Liberation Mono",monospace;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Inter,"Helvetica Neue",Arial,sans-serif;
}
*{box-sizing:border-box}
html{background:var(--bg)}
body{margin:0;color:var(--ink);font:14px/1.6 var(--sans);
  background:
    radial-gradient(900px 420px at 10% -8%,rgba(34,211,238,.10),transparent 60%),
    radial-gradient(720px 380px at 96% -2%,rgba(56,189,248,.08),transparent 55%),
    var(--bg);
  -webkit-font-smoothing:antialiased}
.wrap{max-width:1120px;margin:0 auto;padding:46px 26px 70px}
.eyebrow{display:inline-flex;align-items:center;gap:9px;font:700 11px/1 var(--mono);
  letter-spacing:.2em;text-transform:uppercase;color:var(--accent)}
.eyebrow::before{content:"";width:22px;height:2px;border-radius:2px;
  background:linear-gradient(90deg,var(--accent),transparent)}
h1{font-size:32px;line-height:1.15;letter-spacing:-.7px;margin:14px 0 10px;font-weight:750}
.sub{color:var(--dim);margin:0 0 18px;max-width:840px}
.sub code{font:12.5px var(--mono);color:var(--accent-2);background:rgba(34,211,238,.09);
  padding:1px 6px;border-radius:6px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 26px}
.chips span{font:600 12px/1 var(--mono);color:var(--dim);border:1px solid var(--line);
  background:rgba(13,20,34,.72);padding:7px 11px;border-radius:999px}
.chips b{color:var(--ink);font-weight:700}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(184px,1fr));gap:12px}
.card{position:relative;background:linear-gradient(180deg,var(--panel-2),var(--panel));
  border:1px solid var(--line);border-radius:14px;padding:15px 16px 14px;overflow:hidden}
.card::before{content:"";position:absolute;inset:0 0 auto 0;height:2px;
  background:linear-gradient(90deg,var(--accent),rgba(34,211,238,0))}
.card .label{color:var(--dim);font:700 10.5px/1 var(--mono);text-transform:uppercase;letter-spacing:.12em}
.card .value{font:750 27px/1.15 var(--mono);margin-top:8px;letter-spacing:-.5px}
.card .value small{display:block;font:500 12px/1.4 var(--sans);color:var(--dim);
  margin-top:5px;letter-spacing:0}
.card.lead .value{color:var(--accent)}
.toolbar{position:sticky;top:10px;z-index:5;display:flex;flex-wrap:wrap;align-items:center;gap:10px;
  margin:26px 0 12px;padding:10px 12px;border:1px solid var(--line);border-radius:14px;
  background:rgba(9,14,24,.86);backdrop-filter:blur(8px)}
.seg{display:inline-flex;padding:3px;gap:2px;border:1px solid var(--line);border-radius:11px;
  background:rgba(13,20,34,.9)}
.seg button{appearance:none;border:0;background:transparent;color:var(--dim);
  font:600 12px/1 var(--mono);padding:7px 11px;border-radius:8px;cursor:pointer}
.seg button:hover{color:var(--ink)}
.seg button[aria-pressed="true"]{background:rgba(34,211,238,.16);color:var(--accent)}
.pickers{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-left:auto}
.pickers select,.pickers input{font:600 12px/1 var(--mono);color:var(--ink);
  background:rgba(13,20,34,.9);border:1px solid var(--line);border-radius:9px;padding:8px 10px}
.pickers input{width:150px}
.pickers select:focus,.pickers input:focus{outline:none;border-color:var(--accent)}
.spacer{width:4px}
h2{display:flex;align-items:baseline;gap:10px;font:700 12px/1 var(--mono);text-transform:uppercase;
  letter-spacing:.16em;color:var(--dim);margin:34px 0 12px}
h2 .hint{font:500 11.5px/1 var(--sans);text-transform:none;letter-spacing:0;color:var(--faint)}
.tablewrap{max-height:960px;overflow:auto;border:1px solid var(--line);border-radius:14px;
  background:var(--panel)}
table{width:100%;border-collapse:collapse;font:13px/1.4 var(--mono)}
th,td{padding:10px 12px;text-align:left;white-space:nowrap;border-bottom:1px solid rgba(28,39,64,.7)}
th{position:sticky;top:0;z-index:1;background:#0b1322;font:700 10.5px/1 var(--mono);
  text-transform:uppercase;letter-spacing:.1em;color:var(--dim);border-bottom:1px solid var(--line-2)}
th.num,td.num{text-align:right}
th.sortable{cursor:pointer;user-select:none}
th.sortable:hover{color:var(--ink)}
th.sortable::after{content:"\\2195";margin-left:6px;opacity:.35}
th[aria-sort="descending"]::after{content:"\\2193";opacity:.9;color:var(--accent)}
th[aria-sort="ascending"]::after{content:"\\2191";opacity:.9;color:var(--accent)}
tbody tr:hover{background:rgba(34,211,238,.05)}
tbody tr.top1 td{background:rgba(34,211,238,.07)}
tbody tr:last-child td{border-bottom:none}
.badge{display:inline-flex;align-items:center;justify-content:center;min-width:22px;height:22px;
  border-radius:7px;font:700 11px/1 var(--mono);color:var(--dim);background:#141d31;
  border:1px solid var(--line)}
.badge.b1{color:#04121c;background:linear-gradient(180deg,#67e8f9,#22d3ee);border-color:transparent}
.badge.b2{color:#04121c;background:linear-gradient(180deg,#a5f3fc,#38bdf8);border-color:transparent}
.badge.b3{color:#04121c;background:linear-gradient(180deg,#bae6fd,#7dd3fc);border-color:transparent}
.chip{display:inline-block;font:600 11.5px/1 var(--mono);color:var(--ink);
  background:#16213a;border:1px solid var(--line-2);border-radius:999px;padding:5px 9px}
.chip.ret{color:#a5f3fc;background:rgba(34,211,238,.10);border-color:rgba(34,211,238,.28)}
.barcell{width:150px}
.bar{height:7px;border-radius:4px;background:#1a2438;overflow:hidden;min-width:90px}
.bar>span{display:block;height:100%;border-radius:4px;
  background:linear-gradient(90deg,#0e7490,#22d3ee)}
.heat{display:grid;gap:6px;align-items:stretch}
.hhead{font:700 10.5px/1 var(--mono);text-transform:uppercase;letter-spacing:.08em;
  color:var(--dim);padding:6px 4px;text-align:center}
.hrow{font:600 12px/1 var(--mono);color:var(--dim);display:flex;align-items:center;padding:0 4px}
.hcell{border-radius:10px;padding:11px 4px;text-align:center;font:700 13px/1 var(--mono);
  border:1px solid rgba(34,211,238,.14)}
.hcell.empty{color:var(--faint);border-color:var(--line);background:transparent}
.hcell.hot{border-color:rgba(34,211,238,.85);box-shadow:0 0 0 1px rgba(34,211,238,.35) inset}
.note{color:var(--dim);font-size:12.5px;margin-top:14px;max-width:860px}
footer{margin-top:46px;padding-top:18px;border-top:1px solid var(--line);color:var(--faint);
  font:500 12px/1.6 var(--mono);display:flex;flex-wrap:wrap;gap:6px 18px;justify-content:space-between}
@media (max-width:720px){h1{font-size:25px}.pickers{margin-left:0}.wrap{padding:30px 16px 50px}}
"""

SCRIPT = """
(function () {
  var node = document.getElementById("sweep-data");
  if (!node || !node.textContent) { return; }
  var data;
  try { data = JSON.parse(node.textContent); } catch (err) { return; }
  var rows = data.rows || [];
  var meta = data.meta || {};
  var initial = data["default"] || {};
  var state = {
    metric: initial.metric || "ndcg",
    k: initial.k,
    sortKey: null,
    sortDir: -1,
    chunker: "all",
    retriever: "all",
    query: ""
  };
  var $ = function (id) { return document.getElementById(id); };

  function esc(text) {
    return String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function fix(value, digits) { return Number(value).toFixed(digits); }
  function keyOf(row) { return row.chunker + "\\u0000" + row.retriever + "\\u0000" + row.k; }

  function rowsAtK(k) {
    return rows.filter(function (row) { return row.k === k; });
  }
  function rankedAt(k, metric) {
    return rowsAtK(k).slice().sort(function (a, b) {
      return (b[metric] - a[metric])
        || String(a.chunker).localeCompare(String(b.chunker))
        || String(a.retriever).localeCompare(String(b.retriever));
    });
  }
  function rankMap(k, metric) {
    var map = {};
    var list = rankedAt(k, metric);
    for (var i = 0; i < list.length; i += 1) { map[keyOf(list[i])] = i + 1; }
    return map;
  }
  function filtered() {
    var q = state.query.trim().toLowerCase();
    return rankedAt(state.k, state.metric).filter(function (row) {
      if (state.chunker !== "all" && row.chunker !== state.chunker) { return false; }
      if (state.retriever !== "all" && row.retriever !== state.retriever) { return false; }
      if (q && (row.chunker + "/" + row.retriever).toLowerCase().indexOf(q) === -1) { return false; }
      return true;
    });
  }
  function heatStyle(value, low, high) {
    var t = high <= low ? 1 : Math.max(0, Math.min(1, (value - low) / (high - low)));
    var alpha = 0.08 + 0.78 * t;
    return {
      css: "background:rgba(34,211,238," + fix(alpha, 3) + ");color:"
        + (t >= 0.58 ? "#06121c" : "#dbeafe"),
      hot: t >= 0.999
    };
  }
  function svgBars(list, metric, top) {
    var width = 760, height = 34, labelW = 210, barW = width - labelW - 70;
    if (!list.length) { return ""; }
    var parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="' + width + '" height="'
      + (height * list.length) + '" role="img" aria-label="metric bars">'];
    for (var i = 0; i < list.length; i += 1) {
      var row = list[i], value = Number(row[metric]) || 0, top_i = i * height;
      var usable = top <= 0 ? barW : Math.max(0, Math.min(1, value / top)) * barW;
      parts.push('<text x="0" y="' + (top_i + 21) + '" fill="#92a4bf" font-size="12"'
        + ' font-family="ui-monospace,Consolas,monospace">'
        + esc(row.chunker + "/" + row.retriever) + "</text>");
      parts.push('<rect x="' + labelW + '" y="' + (top_i + 10) + '" width="' + barW
        + '" height="12" rx="6" fill="#1a2438"/>');
      parts.push('<rect x="' + labelW + '" y="' + (top_i + 10) + '" width="' + fix(usable, 2)
        + '" height="12" rx="6" fill="#22d3ee"/>');
      parts.push('<text x="' + (labelW + barW + 10) + '" y="' + (top_i + 21)
        + '" fill="#e8eefb" font-size="12" font-family="ui-monospace,Consolas,monospace">'
        + fix(value, 3) + "</text>");
    }
    parts.push("</svg>");
    return parts.join("");
  }

  function renderCards() {
    var ranked = rankedAt(state.k, state.metric);
    if (!ranked.length) { return; }
    var best = ranked[0], worst = ranked[ranked.length - 1];
    var spread = (best[state.metric] - worst[state.metric]) * 100;
    var cards = [
      ["best " + state.metric + "@" + state.k, fix(best[state.metric], 3),
        best.chunker + " + " + best.retriever, "lead"],
      ["configurations", String(rows.length),
        meta.chunkers.length + " chunkers x " + meta.retrievers.length + " retrievers x "
        + meta.ks.length + " cutoffs", ""],
      ["corpus", meta.documents + " docs", meta.queries + " gold queries", ""],
      ["median latency", fix(best.p50_ms, 2) + " ms", "p95 " + fix(best.p95_ms, 2) + " ms", ""],
      ["metric spread", fix(spread, 1), "points between best and worst", ""]
    ];
    var html = "";
    for (var i = 0; i < cards.length; i += 1) {
      html += '<div class="card ' + cards[i][3] + '"><div class="label">' + esc(cards[i][0])
        + '</div><div class="value">' + esc(cards[i][1]) + "<small> " + esc(cards[i][2])
        + "</small></div></div>";
    }
    $("cards").innerHTML = html;
  }

  function renderTable() {
    var body = $("lb-body");
    if (!body) { return; }
    var ranks = rankMap(state.k, state.metric);
    var ranked = rankedAt(state.k, state.metric);
    var top = ranked.length ? Math.max(ranked[0][state.metric], 1e-9) : 1;
    var list = filtered();
    if (state.sortKey) {
      var key = state.sortKey, dir = state.sortDir;
      list = list.slice().sort(function (a, b) {
        var av = a[key], bv = b[key];
        if (typeof av === "number" && typeof bv === "number") { return (av - bv) * dir; }
        return String(av).localeCompare(String(bv)) * dir;
      });
    }
    var html = "";
    for (var i = 0; i < list.length; i += 1) {
      var row = list[i];
      var rank = ranks[keyOf(row)] || (i + 1);
      var cl = rank <= 3 ? "b" + rank : "bx";
      var pct = 100 * row[state.metric] / top;
      html += "<tr" + (rank === 1 ? ' class="top1"' : "") + ">"
        + '<td class="rank"><span class="badge ' + cl + '">' + rank + "</span></td>"
        + '<td><span class="chip">' + esc(row.chunker) + "</span></td>"
        + '<td><span class="chip ret">' + esc(row.retriever) + "</span></td>"
        + '<td class="num">' + row.k + "</td>"
        + '<td class="num">' + fix(row.recall, 3) + "</td>"
        + '<td class="num">' + fix(row.precision, 3) + "</td>"
        + '<td class="num">' + fix(row.mrr, 3) + "</td>"
        + '<td class="num">' + fix(row.ndcg, 3) + "</td>"
        + '<td class="num">' + fix(row.p50_ms, 2) + "</td>"
        + '<td class="num">' + fix(row.p95_ms, 2) + "</td>"
        + '<td class="barcell"><div class="bar"><span style="width:' + fix(pct, 2)
        + '%"></span></div></td></tr>';
    }
    if (!html) {
      html = '<tr><td colspan="11" class="note">no recipe matches the current filters</td></tr>';
    }
    body.innerHTML = html;
    var counter = $("lb-count");
    if (counter) {
      counter.textContent = list.length + " of " + rowsAtK(state.k).length
        + " recipes at k=" + state.k + ", ranked by " + state.metric;
    }
  }

  function renderHeat() {
    var host = $("heat");
    if (!host) { return; }
    var byKey = {};
    var values = [];
    for (var i = 0; i < rows.length; i += 1) {
      if (rows[i].k !== state.k) { continue; }
      byKey[rows[i].chunker + "\\u0000" + rows[i].retriever] = rows[i][state.metric];
      values.push(rows[i][state.metric]);
    }
    var low = values.length ? Math.min.apply(null, values) : 0;
    var high = values.length ? Math.max.apply(null, values) : 1;
    host.style.gridTemplateColumns = "120px repeat(" + meta.retrievers.length + ",minmax(0,1fr))";
    var html = '<div class="hhead">chunker</div>';
    for (var c = 0; c < meta.retrievers.length; c += 1) {
      html += '<div class="hhead">' + esc(meta.retrievers[c]) + "</div>";
    }
    for (var r = 0; r < meta.chunkers.length; r += 1) {
      html += '<div class="hrow">' + esc(meta.chunkers[r]) + "</div>";
      for (var j = 0; j < meta.retrievers.length; j += 1) {
        var value = byKey[meta.chunkers[r] + "\\u0000" + meta.retrievers[j]];
        if (value === undefined) {
          html += '<div class="hcell empty">-</div>';
          continue;
        }
        var style = heatStyle(value, low, high);
        html += '<div class="hcell' + (style.hot ? " hot" : "") + '" style="' + style.css
          + '">' + fix(value, 3) + "</div>";
      }
    }
    host.innerHTML = html;
  }

  function renderBars() {
    var host = $("bars");
    if (!host) { return; }
    var list = filtered().slice(0, 12);
    var max = list.length ? Math.max.apply(null, list.map(function (r) { return r[state.metric]; })) : 0;
    host.innerHTML = svgBars(list, state.metric, max);
    var title = $("bars-title");
    if (title) { title.textContent = state.metric + "@" + state.k + " by recipe"; }
  }

  function renderAll() {
    renderCards();
    renderTable();
    renderHeat();
    renderBars();
  }

  Array.prototype.forEach.call(document.querySelectorAll("[data-metric]"), function (btn) {
    btn.addEventListener("click", function () {
      state.metric = btn.getAttribute("data-metric");
      Array.prototype.forEach.call(document.querySelectorAll("[data-metric]"), function (other) {
        other.setAttribute("aria-pressed", other === btn ? "true" : "false");
      });
      renderAll();
    });
  });
  Array.prototype.forEach.call(document.querySelectorAll("[data-k]"), function (btn) {
    btn.addEventListener("click", function () {
      state.k = Number(btn.getAttribute("data-k"));
      Array.prototype.forEach.call(document.querySelectorAll("[data-k]"), function (other) {
        other.setAttribute("aria-pressed", other === btn ? "true" : "false");
      });
      renderAll();
    });
  });
  Array.prototype.forEach.call(document.querySelectorAll("th[data-key]"), function (th) {
    th.addEventListener("click", function () {
      var key = th.getAttribute("data-key");
      if (state.sortKey === key) { state.sortDir = -state.sortDir; }
      else { state.sortKey = key; state.sortDir = key === "chunker" || key === "retriever" ? 1 : -1; }
      Array.prototype.forEach.call(document.querySelectorAll("th[data-key]"), function (other) {
        other.removeAttribute("aria-sort");
      });
      th.setAttribute("aria-sort", state.sortDir > 0 ? "ascending" : "descending");
      renderTable();
    });
  });
  var chunkSel = $("f-chunker"), retSel = $("f-retriever"), queryBox = $("f-query");
  if (chunkSel) { chunkSel.addEventListener("change", function () { state.chunker = chunkSel.value; renderTable(); renderBars(); }); }
  if (retSel) { retSel.addEventListener("change", function () { state.retriever = retSel.value; renderTable(); renderBars(); }); }
  if (queryBox) { queryBox.addEventListener("input", function () { state.query = queryBox.value; renderTable(); renderBars(); }); }
})();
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
            '<text x="0" y="' + str(top + 21) + '" fill="#92a4bf" font-size="12" '
            'font-family="ui-monospace,Consolas,monospace">' + esc(label) + "</text>"
        )
        parts.append(
            '<rect x="' + str(label_w) + '" y="' + str(top + 10) + '" width="' + str(bar_w)
            + '" height="12" rx="6" fill="#1a2438"/>'
        )
        parts.append(
            '<rect x="' + str(label_w) + '" y="' + str(top + 10) + '" width="'
            + format(usable, ".2f") + '" height="12" rx="6" fill="#22d3ee"/>'
        )
        parts.append(
            '<text x="' + str(label_w + bar_w + 10) + '" y="' + str(top + 21)
            + '" fill="#e8eefb" font-size="12" '
            'font-family="ui-monospace,Consolas,monospace">'
            + format(value, ".3f") + "</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def _heat_style(value: float, low: float, high: float) -> tuple[str, bool]:
    """Cell background/ink for a heatmap value. Returns (css, is_hot)."""
    t = 1.0 if high <= low else max(0.0, min(1.0, (value - low) / (high - low)))
    alpha = 0.08 + 0.78 * t
    ink = "#06121c" if t >= 0.58 else "#dbeafe"
    return "background:rgba(34,211,238," + format(alpha, ".3f") + ");color:" + ink, t >= 0.999


def _payload(result: SweepResult, k: int, metric: str, title: str) -> dict[str, Any]:
    """Everything the page needs, as plain JSON-able values."""
    rows = []
    for row in result.rows:
        rows.append(
            {
                "chunker": row.chunker,
                "retriever": row.retriever,
                "k": row.k,
                "recall": round(row.recall, 4),
                "precision": round(row.precision, 4),
                "mrr": round(row.mrr, 4),
                "ndcg": round(row.ndcg, 4),
                "p50_ms": round(row.p50_ms, 2),
                "p95_ms": round(row.p95_ms, 2),
            }
        )
    return {
        "meta": {
            "title": title,
            "documents": result.documents,
            "queries": result.queries,
            "chunkers": list(result.chunkers),
            "retrievers": list(result.retrievers),
            "ks": list(result.ks),
            "size": result.size,
            "overlap": result.overlap,
        },
        "default": {"metric": metric, "k": k},
        "rows": rows,
    }


def _embed_json(payload: dict[str, Any]) -> str:
    """JSON safe to sit inside a <script type="application/json"> element."""
    text = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _cards_html(result: SweepResult, k: int, metric: str) -> str:
    ranked = result.ranked(k, metric)
    best = ranked[0]
    worst = ranked[-1]
    cards = [
        (
            "best " + metric + "@" + str(k),
            format(getattr(best, metric), ".3f"),
            best.chunker + " + " + best.retriever,
            "lead",
        ),
        (
            "configurations",
            str(len(result.rows)),
            str(len(result.chunkers)) + " chunkers x " + str(len(result.retrievers))
            + " retrievers x " + str(len(result.ks)) + " cutoffs",
            "",
        ),
        (
            "corpus",
            str(result.documents) + " docs",
            str(result.queries) + " gold queries",
            "",
        ),
        (
            "median latency",
            format(best.p50_ms, ".2f") + " ms",
            "p95 " + format(best.p95_ms, ".2f") + " ms",
            "",
        ),
        (
            "metric spread",
            format((getattr(best, metric) - getattr(worst, metric)) * 100, ".1f"),
            "points between best and worst",
            "",
        ),
    ]
    return "".join(
        '<div class="card' + (" " + klass if klass else "") + '"><div class="label">' + esc(label)
        + '</div><div class="value">' + esc(value) + "<small> " + esc(sub) + "</small></div></div>"
        for label, value, sub, klass in cards
    )


def _static_table(result: SweepResult, k: int, metric: str) -> str:
    ranked = result.ranked(k, metric)
    best_value = max((getattr(row, metric) for row in ranked), default=0.0) or 1.0
    body = []
    for rank, row in enumerate(ranked, 1):
        badge = "b" + str(rank) if rank <= 3 else "bx"
        body.append(
            "<tr" + (' class="top1"' if rank == 1 else "") + ">"
            '<td class="rank"><span class="badge ' + badge + '">' + str(rank) + "</span></td>"
            '<td><span class="chip">' + esc(row.chunker) + "</span></td>"
            '<td><span class="chip ret">' + esc(row.retriever) + "</span></td>"
            '<td class="num">' + str(row.k) + "</td>"
            '<td class="num">' + format(row.recall, ".3f") + "</td>"
            '<td class="num">' + format(row.precision, ".3f") + "</td>"
            '<td class="num">' + format(row.mrr, ".3f") + "</td>"
            '<td class="num">' + format(row.ndcg, ".3f") + "</td>"
            '<td class="num">' + format(row.p50_ms, ".2f") + "</td>"
            '<td class="num">' + format(row.p95_ms, ".2f") + "</td>"
            '<td class="barcell"><div class="bar"><span style="width:'
            + format(100.0 * getattr(row, metric) / best_value, ".2f") + '%"></span></div></td>'
            "</tr>"
        )
    return "".join(body)


def _static_heat(result: SweepResult, k: int, metric: str) -> str:
    by_key = {
        (row.chunker, row.retriever): float(getattr(row, metric))
        for row in result.rows
        if row.k == k
    }
    values = list(by_key.values())
    low = min(values) if values else 0.0
    high = max(values) if values else 1.0
    parts = [
        '<div class="heat" id="heat" style="grid-template-columns:120px repeat('
        + str(len(result.retrievers)) + ',minmax(0,1fr))">',
        '<div class="hhead">chunker</div>',
    ]
    for retriever in result.retrievers:
        parts.append('<div class="hhead">' + esc(retriever) + "</div>")
    for chunker in result.chunkers:
        parts.append('<div class="hrow">' + esc(chunker) + "</div>")
        for retriever in result.retrievers:
            value = by_key.get((chunker, retriever))
            if value is None:
                parts.append('<div class="hcell empty">-</div>')
                continue
            style, hot = _heat_style(value, low, high)
            parts.append(
                '<div class="hcell' + (" hot" if hot else "") + '" style="' + style + '">'
                + format(value, ".3f") + "</div>"
            )
    parts.append("</div>")
    return "".join(parts)


def render_report(
    result: SweepResult,
    k: int = 5,
    metric: str = "ndcg",
    title: str = "rag-lite retrieval leaderboard",
) -> str:
    """Full HTML document; every number comes from the passed SweepResult."""
    if metric not in METRICS:
        raise ValueError("unsupported metric " + repr(metric))
    if not result.rows:
        raise ValueError("cannot render a report from an empty sweep")
    if not any(row.k == k for row in result.rows):
        k = sorted({row.k for row in result.rows})[-1]
    ranked = result.ranked(k, metric)
    best = ranked[0]

    chips = "".join(
        "<span>" + esc(label) + " <b>" + esc(value) + "</b></span>"
        for label, value in [
            ("docs", result.documents),
            ("queries", result.queries),
            ("chunk", str(result.size) + "/" + str(result.overlap)),
            ("grid", str(len(result.chunkers)) + "x" + str(len(result.retrievers))
             + "x" + str(len(result.ks))),
            ("view", metric + "@" + str(k)),
        ]
    )

    metric_buttons = "".join(
        '<button type="button" data-metric="' + name + '" aria-pressed="'
        + ("true" if name == metric else "false") + '">' + name + "</button>"
        for name in METRICS
    )
    k_buttons = "".join(
        '<button type="button" data-k="' + str(cut) + '" aria-pressed="'
        + ("true" if cut == k else "false") + '">k=' + str(cut) + "</button>"
        for cut in result.ks
    )
    chunker_options = "".join(
        '<option value="' + esc(name) + '">' + esc(name) + "</option>" for name in result.chunkers
    )
    retriever_options = "".join(
        '<option value="' + esc(name) + '">' + esc(name) + "</option>"
        for name in result.retrievers
    )

    header_cells = (
        '<th class="sortable" data-key="chunker">chunker</th>'
        '<th class="sortable" data-key="retriever">retriever</th>'
        '<th class="sortable num" data-key="k">k</th>'
        '<th class="sortable num" data-key="recall">recall</th>'
        '<th class="sortable num" data-key="precision">precision</th>'
        '<th class="sortable num" data-key="mrr">mrr</th>'
        '<th class="sortable num" data-key="ndcg">ndcg</th>'
        '<th class="sortable num" data-key="p50_ms">p50 ms</th>'
        '<th class="sortable num" data-key="p95_ms">p95 ms</th>'
        '<th class="num">' + esc(metric) + "@" + str(k) + " bar</th>"
    )

    bars = svg_bars(
        [
            (row.chunker + "/" + row.retriever, getattr(row, metric), getattr(best, metric))
            for row in ranked[:12]
        ]
    )

    return (
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>" + esc(title) + "</title><style>" + CSS + "</style></head><body><div class=\"wrap\">"
        "<header><div class=\"eyebrow\">rag-lite retrieval leaderboard</div>"
        "<h1>" + esc(title) + "</h1>"
        "<p class=\"sub\">Generated by <code>rag-lite report</code> from a real sweep over "
        + esc(result.documents) + " documents and " + esc(result.queries)
        + " queries at chunk size " + esc(result.size) + "/" + esc(result.overlap)
        + ". Every number is measured; switch metric, cutoff or sort a column below.</p>"
        "<div class=\"chips\">" + chips + "</div></header>"
        "<div class=\"cards\" id=\"cards\">" + _cards_html(result, k, metric) + "</div>"
        "<div class=\"toolbar\" aria-label=\"report controls\">"
        "<div class=\"seg\" role=\"group\" aria-label=\"metric\">" + metric_buttons + "</div>"
        "<div class=\"seg\" role=\"group\" aria-label=\"cutoff\">" + k_buttons + "</div>"
        "<div class=\"pickers\">"
        "<select id=\"f-chunker\" aria-label=\"filter by chunker\"><option value=\"all\">all chunkers"
        "</option>" + chunker_options + "</select>"
        "<select id=\"f-retriever\" aria-label=\"filter by retriever\"><option value=\"all\">all "
        "retrievers</option>" + retriever_options + "</select>"
        "<input id=\"f-query\" type=\"search\" placeholder=\"filter recipe...\" aria-label=\"filter "
        "recipes\"></div></div>"
        "<h2>Leaderboard <span class=\"hint\" id=\"lb-count\">" + str(len(ranked))
        + " of " + str(len(ranked)) + " recipes at k=" + str(k) + ", ranked by " + esc(metric)
        + "</span></h2>"
        "<div class=\"tablewrap\"><table><thead><tr><th>#</th>" + header_cells
        + "</tr></thead><tbody id=\"lb-body\">" + _static_table(result, k, metric)
        + "</tbody></table></div>"
        "<h2>" + esc(metric) + "@" + str(k) + " heatmap <span class=\"hint\">chunker x retriever, "
        "darker is stronger</span></h2>" + _static_heat(result, k, metric)
        + "<h2><span id=\"bars-title\">" + esc(metric) + "@" + str(k) + " by recipe</span>"
        " <span class=\"hint\">top " + str(len(ranked[:12])) + " of " + str(len(ranked))
        + " recipes</span></h2><div id=\"bars\">" + bars + "</div>"
        + "<p class=\"note\">Gold ids are documents; a document is credited at the rank of its best "
        "chunk and duplicate chunks of the same document are collapsed, so a single document cannot "
        "occupy several slots. Latency moves between runs and machines; the metric columns do "
        "not.</p>"
        "<footer><span>rag-lite - deterministic, offline retrieval evaluation. "
        "No model weights, no network calls, no sampling.</span>"
        "<span>self-contained HTML: inline CSS, inline SVG, one inline script, zero network "
        "requests</span></footer>"
        "</div>"
        "<script type=\"application/json\" id=\"sweep-data\">"
        + _embed_json(_payload(result, k, metric, title)) + "</script>"
        "<script>" + SCRIPT + "</script>"
        "</body></html>\n"
    )
