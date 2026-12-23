"""Human-readable and machine-readable renderers.

Terminals get ANSI colour only when stdout is a TTY (or --color is forced), so
piping to a file gives byte-identical plain text. Deterministic: no timestamps,
no locale-dependent formatting, no hash-ordering leakage.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from .baseline import BaselineComparison
from .evaluate import SweepResult
from .explain import ChunkExplanation
from .metrics import EvalSummary
from .retrievers.base import Hit

RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
RED = "\x1b[31m"
GREEN = "\x1b[32m"
YELLOW = "\x1b[33m"
BLUE = "\x1b[34m"
CYAN = "\x1b[36m"
GREY = "\x1b[90m"


class Palette:
    """ANSI painter that can be globally disabled for stable piped output."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def paint(self, text: str, *codes: str) -> str:
        if not self.enabled or not codes:
            return text
        return "".join(codes) + text + RESET

    def bold(self, text: str) -> str:
        return self.paint(text, BOLD)

    def dim(self, text: str) -> str:
        return self.paint(text, DIM)

    def ok(self, text: str) -> str:
        return self.paint(text, GREEN)

    def warn(self, text: str) -> str:
        return self.paint(text, YELLOW)

    def bad(self, text: str) -> str:
        return self.paint(text, RED)

    def head(self, text: str) -> str:
        return self.paint(text, BOLD, CYAN)

    def accent(self, text: str) -> str:
        return self.paint(text, BLUE)

    def best(self, text: str) -> str:
        """Strongest value in a column or grid: bold green."""
        return self.paint(text, BOLD, GREEN)


def visible_len(text: str) -> int:
    """Length ignoring ANSI escape sequences (table alignment with colour)."""
    length = 0
    in_escape = False
    for char in text:
        if char == "\x1b":
            in_escape = True
        elif in_escape:
            if char.isalpha():
                in_escape = False
        else:
            length += 1
    return length


def pad(text: str, width: int, align: str = "left") -> str:
    gap = max(0, width - visible_len(text))
    if align == "right":
        return " " * gap + text
    return text + " " * gap


def table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    aligns: Sequence[str] | None = None,
    palette: Palette | None = None,
) -> str:
    """Simple column table with visible-width aware padding."""
    palette = palette or Palette(False)
    aligns = aligns or ["left"] * len(headers)
    widths = [visible_len(str(h)) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], visible_len(str(cell)))
    head = "  ".join(
        palette.bold(pad(str(h), widths[i], "left")) for i, h in enumerate(headers)
    )
    rule = "  ".join(palette.dim("-" * widths[i]) for i in range(len(headers)))
    body = [
        "  ".join(pad(str(cell), widths[i], aligns[i]) for i, cell in enumerate(row))
        for row in rows
    ]
    return "\n".join([head, rule, *body]) if body else "\n".join([head, rule])


def bar(value: float, scale: float, width: int = 24, char: str = "#") -> str:
    if scale <= 0:
        return ""
    filled = round((value / scale) * width)
    filled = max(0, min(width, filled))
    return char * filled + "." * (width - filled)


def preview_text(text: str, preview: int = 96) -> str:
    """Collapse whitespace and drop leading markdown heading marks for display.

    Only used for previews: the indexed text is untouched, so scores do not move.
    """
    cleaned = " ".join(text.split())
    while cleaned.startswith("#"):
        cleaned = cleaned.lstrip("#").lstrip()
    if len(cleaned) > preview:
        cleaned = cleaned[: preview - 1].rsplit(" ", 1)[0] + "..."
    return cleaned


def format_hit(
    index_hit: Hit, rank: int, palette: Palette, preview: int = 96, scale: float = 0.0
) -> str:
    text = preview_text(index_hit.text, preview)
    location = index_hit.heading or index_hit.title
    head = (
        palette.bold(str(rank).rjust(2) + ". ")
        + palette.accent(index_hit.doc_id)
        + palette.dim("  score=" + format(index_hit.score, ".4f"))
    )
    if scale > 0:
        head += "  " + palette.dim(bar(index_hit.score, scale, 18))
    return head + "\n    " + palette.dim("[" + location + "] ") + text


def search_results(
    query: str,
    hits: Sequence[Hit],
    palette: Palette,
    elapsed_ms: float | None = None,
    retriever: str = "",
) -> str:
    lines = [
        palette.head("query: ") + query,
        palette.dim(
            "retriever: " + retriever
            + ("  |  " + format(elapsed_ms, ".1f") + " ms" if elapsed_ms is not None else "")
            + "  |  " + str(len(hits)) + " hits"
        ),
        "",
    ]
    if not hits:
        lines.append(palette.warn("no matching chunks - try fewer or different terms"))
        return "\n".join(lines)
    scale = max(hit.score for hit in hits)
    for position, hit in enumerate(hits, 1):
        lines.append(format_hit(hit, position, palette, scale=scale))
    return "\n".join(lines)


def why_report(
    query: str,
    explanations: Sequence[ChunkExplanation],
    palette: Palette,
    k1: float = 1.2,
    b: float = 0.75,
) -> str:
    lines = [
        palette.head("why: ") + query,
        palette.dim("BM25 term contributions, k1=" + str(k1) + " b=" + str(b)
                    + "  (score = sum of contributions)"),
        "",
    ]
    if not explanations:
        lines.append(palette.warn("nothing matched - no term in the query is in the index"))
        return "\n".join(lines)
    for position, explanation in enumerate(explanations, 1):
        lines.append(
            palette.bold(str(position) + ". " + explanation.doc_id)
            + palette.dim(
                "  chunk=" + explanation.chunk_id
                + "  score=" + format(explanation.score, ".4f")
            )
        )
        if explanation.heading:
            lines.append("   " + palette.accent("[" + explanation.heading + "]"))
        rows = [
            [
                term.term,
                str(term.tf),
                str(term.df),
                format(term.idf, ".3f"),
                format(term.contribution, ".4f"),
                format(term.share * 100.0, ".1f") + "%",
                bar(term.contribution, explanation.terms[0].contribution, 18),
            ]
            for term in explanation.terms
        ]
        lines.append(
            "\n".join(
                "   " + line
                for line in table(
                    ["term", "tf", "df", "idf", "contrib", "share", "share bar"],
                    rows,
                    aligns=["left", "right", "right", "right", "right", "right", "left"],
                    palette=palette,
                ).splitlines()
            )
        )
        if explanation.unmatched:
            lines.append(
                "   " + palette.dim("not in this chunk: " + ", ".join(explanation.unmatched))
            )
        if explanation.preview:
            lines.append("   " + palette.dim(explanation.preview))
        lines.append("")
    return "\n".join(lines).rstrip()



def column_bests(summaries: Sequence[Any]) -> dict[str, Any]:
    """Best value per numeric column among the rows shown (fastest latency wins)."""
    marks: dict[str, Any] = {}
    for key in ("recall", "precision", "mrr", "ndcg"):
        values = [getattr(row, key) for row in summaries]
        marks[key] = max(values) if values else None
    latencies = [row.p50_ms for row in summaries]
    marks["p50_ms"] = min(latencies) if latencies else None
    return marks


def _best_cell(value: Any, text: str, best_value: Any, palette: Palette) -> str:
    if best_value is not None and abs(float(value) - float(best_value)) < 1e-12:
        return palette.best(text)
    return text


def leaderboard(
    result: SweepResult,
    palette: Palette,
    k: int = 5,
    metric: str = "ndcg",
    top: int = 12,
    label: str = "",
) -> str:
    """Ranked table for one cutoff; bars are relative to the best/worst rows shown."""
    ranked = result.ranked(k, metric)
    shown = ranked[:top]
    values = [getattr(row, metric) for row in shown] or [0.0]
    high, low = max(values), min(values)
    span = (high - low) or 1.0
    marks = column_bests(shown)
    rows = []
    for position, summary in enumerate(shown, 1):
        rows.append(
            [
                str(position),
                summary.chunker,
                summary.retriever,
                str(summary.k),
                _best_cell(summary.recall, format(summary.recall, ".3f"), marks["recall"], palette),
                _best_cell(
                    summary.precision, format(summary.precision, ".3f"), marks["precision"], palette
                ),
                _best_cell(summary.mrr, format(summary.mrr, ".3f"), marks["mrr"], palette),
                _best_cell(summary.ndcg, format(summary.ndcg, ".3f"), marks["ndcg"], palette),
                _best_cell(summary.p50_ms, format(summary.p50_ms, ".2f"), marks["p50_ms"], palette),
                bar(getattr(summary, metric) - low, span, 12),
            ]
        )
    header = (
        palette.head(label or "leaderboard")
        + palette.dim(
            "  " + metric + "@" + str(k) + "  -  top " + str(len(shown)) + " of "
            + str(len(ranked)) + " recipes"
        )
    )
    body = table(
        [
            "#",
            "chunker",
            "retriever",
            "k",
            "recall",
            "prec",
            "mrr",
            "ndcg",
            "p50ms",
            "rel bar",
        ],
        rows,
        aligns=["right", "left", "left", "right", "right", "right", "right", "right", "right", "left"],
        palette=palette,
    )
    note = palette.dim(
        "bars are scaled between the best and worst row shown; best value per column is marked; "
        "every number is printed."
    )
    return header + "\n\n" + body + "\n" + note


def cutoff_table(result: SweepResult, palette: Palette) -> str:
    """Best recipe at every cutoff, plus retriever means over the whole grid."""
    rows = []
    for k in result.ks:
        best = result.best(k=k, metric="ndcg")
        if best is None:
            continue
        rows.append(
            [
                str(k),
                best.chunker + " + " + best.retriever,
                format(best.recall, ".3f"),
                format(best.mrr, ".3f"),
                format(best.ndcg, ".3f"),
                format(best.p50_ms, ".2f"),
            ]
        )
    best_rows = table(
        ["k", "best recipe", "recall", "mrr", "ndcg", "p50ms"],
        rows,
        aligns=["right", "left", "right", "right", "right", "right"],
        palette=palette,
    )
    aggregate: dict[str, list[float]] = {}
    for row in result.rows:
        aggregate.setdefault(row.retriever, []).append(row.ndcg)
    means = sorted(
        ((name, sum(values) / len(values)) for name, values in aggregate.items()),
        key=lambda pair: (-pair[1], pair[0]),
    )
    lines = [palette.head("best recipe at each cutoff"), best_rows, ""]
    lines.append(
        palette.head("retriever mean nDCG")
        + palette.dim(
            "  across " + str(len(result.chunkers)) + " chunkers x "
            + str(len(result.ks)) + " cutoffs"
        )
    )
    top_mean = means[0][1] if means else 1.0
    for name, value in means:
        lines.append(
            "  " + pad(name, 12) + format(value, ".4f") + "  " + bar(value, top_mean, 18)
        )
    if len(means) > 1:
        lines.append("")
        lines.append(
            palette.accent(
                "spread: " + format((means[0][1] - means[-1][1]) * 100, ".1f")
                + " mean nDCG points between best (" + means[0][0]
                + ") and worst (" + means[-1][0] + ")"
            )
        )
    return "\n".join(lines)


def comparison_report(
    comparison: BaselineComparison,
    palette: Palette,
    label: str = "regression check",
    max_rows: int = 12,
) -> str:
    """Delta table against a saved sweep: worst drop first, gate verdict last."""
    lines = [
        palette.head(label)
        + palette.dim(
            "  " + comparison.metric + "@" + str(comparison.k)
            + "  |  " + str(len(comparison.rows)) + " matched configurations  |  tolerance -"
            + format(comparison.max_drop, ".4f")
        ),
        palette.dim("  baseline: " + comparison.source),
    ]
    moved = comparison.moved()
    if moved:
        rows = []
        for item in moved[:max_rows]:
            text = ("+" if item.delta >= 0 else "-") + format(abs(item.delta), ".4f")
            if item.delta < -comparison.max_drop - 1e-9:
                text, verdict = palette.bad(text), palette.bad("regressed")
            elif item.delta > 1e-9:
                text, verdict = palette.ok(text), palette.ok("improved")
            else:
                verdict = palette.dim("within tolerance")
            rows.append(
                [
                    item.chunker,
                    item.retriever,
                    format(item.baseline, ".3f"),
                    format(item.current, ".3f"),
                    text,
                    verdict,
                ]
            )
        lines.append("")
        lines.append(
            table(
                ["chunker", "retriever", "baseline", "current", "delta", "verdict"],
                rows,
                aligns=["left", "left", "right", "right", "right", "left"],
                palette=palette,
            )
        )
        if len(moved) > len(rows):
            lines.append(
                palette.dim(
                    "  ... " + str(len(moved) - len(rows))
                    + " more moved rows (--json carries every row)"
                )
            )
    else:
        lines.append("")
        lines.append(palette.dim("  no configuration moved"))
    lines.append(
        "  " + palette.ok("improved " + str(len(comparison.improved())))
        + "   " + palette.bad("regressed " + str(len(comparison.regressions())))
        + "   " + palette.dim("unchanged " + str(len(comparison.unchanged())))
    )
    if comparison.removed:
        lines.append(
            "  " + palette.warn("dropped since baseline: " + ", ".join(comparison.removed))
        )
    if comparison.added:
        lines.append("  " + palette.accent("new since baseline: " + ", ".join(comparison.added)))
    for warning in comparison.warnings:
        lines.append("  " + palette.warn("note: " + warning))
    if comparison.failed:
        lines.append(
            palette.bad(
                "gate failed: " + str(len(comparison.regressions()))
                + " configuration(s) dropped by more than " + format(comparison.max_drop, ".4f")
            )
        )
    else:
        lines.append(
            palette.ok("gate passed: ") + "no configuration dropped by more than "
            + format(comparison.max_drop, ".4f")
        )
    return "\n".join(lines)


def heat_matrix(
    result: SweepResult,
    palette: Palette,
    k: int = 5,
    metric: str = "ndcg",
) -> str:
    """The whole chunker x retriever grid for one cutoff, best cell highlighted."""
    cells: dict[tuple[str, str], float] = {}
    for row in result.rows:
        if row.k == k:
            cells[(row.chunker, row.retriever)] = float(getattr(row, metric))
    if not cells:
        return ""
    best = max(cells.values())
    rows = []
    for chunker in result.chunkers:
        line = [chunker]
        for retriever in result.retrievers:
            value = cells.get((chunker, retriever))
            if value is None:
                line.append(palette.dim("-"))
                continue
            text = format(value, ".3f")
            line.append(palette.best(text) if abs(value - best) < 1e-12 else text)
        rows.append(line)
    body = table(
        ["chunker", *result.retrievers],
        rows,
        aligns=["left", *["right"] * len(result.retrievers)],
        palette=palette,
    )
    header = palette.head("chunker x retriever  ") + palette.dim(
        metric + "@" + str(k) + "  -  rows are chunkers, columns are retrievers, best cell marked"
    )
    return header + "\n\n" + body


def eval_report_text(
    result: SweepResult,
    palette: Palette,
    k: int = 5,
    metric: str = "ndcg",
    top: int = 12,
) -> str:
    return (
        leaderboard(result, palette, k=k, metric=metric, top=top)
        + "\n\n"
        + cutoff_table(result, palette)
        + "\n\n"
        + heat_matrix(result, palette, k=k, metric=metric)
    )


def to_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def summary_lines(summaries: Sequence[EvalSummary], palette: Palette) -> str:
    rows = [
        [
            summary.chunker,
            summary.retriever,
            str(summary.k),
            format(summary.recall, ".3f"),
            format(summary.ndcg, ".3f"),
        ]
        for summary in summaries
    ]
    return table(
        ["chunker", "retriever", "k", "recall", "ndcg"],
        rows,
        aligns=["left", "left", "right", "right", "right"],
        palette=palette,
    )
