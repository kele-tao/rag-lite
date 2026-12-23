"""Regression gate: compare a fresh sweep against one saved by `--json-out`.

The leaderboard answers "which recipe is best right now?". The baseline gate
answers the question a maintainer actually has on a pull request: "did this
change make any configuration worse than it was on Monday?" Configurations are
matched by `(chunker, retriever, k)`, so a renamed or dropped recipe shows up as
removed/added instead of silently vanishing from the comparison.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ConfigError
from .evaluate import SweepResult

METRICS = ("recall", "precision", "mrr", "ndcg")
EPSILON = 1e-9


@dataclass(frozen=True)
class DeltaRow:
    """One configuration, before and after."""

    chunker: str
    retriever: str
    k: int
    baseline: float
    current: float

    @property
    def delta(self) -> float:
        return self.current - self.baseline

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunker": self.chunker,
            "retriever": self.retriever,
            "k": self.k,
            "baseline": round(self.baseline, 4),
            "current": round(self.current, 4),
            "delta": round(self.delta, 4),
        }


@dataclass
class BaselineComparison:
    """Matched rows plus the bookkeeping the report prints."""

    metric: str
    k: int
    max_drop: float
    source: str
    rows: list[DeltaRow] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def regressions(self) -> list[DeltaRow]:
        """Rows that dropped by more than the tolerated amount."""
        return [row for row in self.rows if row.delta < -self.max_drop - EPSILON]

    def improved(self) -> list[DeltaRow]:
        return [row for row in self.rows if row.delta > EPSILON]

    def unchanged(self) -> list[DeltaRow]:
        return [row for row in self.rows if abs(row.delta) <= EPSILON]

    def moved(self) -> list[DeltaRow]:
        """Rows that changed at all, worst drop first."""
        return sorted(
            (row for row in self.rows if abs(row.delta) > EPSILON),
            key=lambda row: (row.delta, row.chunker, row.retriever),
        )

    @property
    def failed(self) -> bool:
        return bool(self.regressions())

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "metric": self.metric,
            "k": self.k,
            "max_drop": self.max_drop,
            "compared": len(self.rows),
            "improved": len(self.improved()),
            "regressed": len(self.regressions()),
            "unchanged": len(self.unchanged()),
            "failed": self.failed,
            "rows": [row.as_dict() for row in self.rows],
            "removed": self.removed,
            "added": self.added,
            "warnings": self.warnings,
        }


def load_baseline(path: str) -> dict[str, Any]:
    """Read a sweep JSON written by `evaluate --json-out`."""
    target = Path(path)
    if not target.is_file():
        raise ConfigError(
            "baseline file not found: " + str(target)
            + " - create one with: rag-lite evaluate <queries.jsonl> --sweep --json-out "
            + str(target)
        )
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ConfigError(
            "baseline is not valid JSON (" + str(target) + "): " + str(error)
        ) from None
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        raise ConfigError(
            "baseline must be a sweep result written by --json-out "
            "(expected a JSON object with a 'rows' list)"
        )
    return payload


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _baseline_rows(
    baseline: dict[str, Any], metric: str, k: int
) -> dict[tuple[str, str], float]:
    parsed: dict[tuple[str, str], float] = {}
    for entry in baseline["rows"]:
        if not isinstance(entry, dict) or entry.get("k") != k:
            continue
        chunker, retriever, value = entry.get("chunker"), entry.get("retriever"), entry.get(metric)
        if isinstance(chunker, str) and isinstance(retriever, str) and _number(value):
            parsed[(chunker, retriever)] = round(float(value), 4)
    return parsed


def compare_with_baseline(
    result: SweepResult,
    baseline: dict[str, Any],
    metric: str = "ndcg",
    k: int | None = None,
    max_drop: float = 0.01,
    source: str = "baseline",
) -> BaselineComparison:
    """Match rows by (chunker, retriever) at one cutoff and diff the metric."""
    if metric not in METRICS:
        raise ConfigError("unknown metric " + repr(metric) + " (choose from " + ", ".join(METRICS) + ")")
    if max_drop < 0:
        raise ConfigError("--max-drop must be zero or positive, got " + str(max_drop))

    cutoffs = sorted({row.k for row in result.rows})
    if not cutoffs:
        raise ConfigError("cannot compare an empty sweep")
    cut = cutoffs[-1] if k is None else k
    if cut not in cutoffs:
        raise ConfigError(
            "current sweep has no rows at k=" + str(cut)
            + " (available: " + ", ".join(str(value) for value in cutoffs) + ")"
        )

    # Both sides are rounded to the four decimals the JSON format stores, so
    # float noise (0.9580000000000001) never counts as a regression.
    current = {
        (row.chunker, row.retriever): round(float(getattr(row, metric)), 4)
        for row in result.rows
        if row.k == cut
    }
    previous = _baseline_rows(baseline, metric, cut)
    if not previous:
        raise ConfigError(
            "baseline has no " + metric + " rows at k=" + str(cut)
            + " - was it produced with the same --k and --metric?"
        )

    comparison = BaselineComparison(
        metric=metric, k=cut, max_drop=max_drop, source=source
    )
    for key in sorted(previous):
        if key in current:
            comparison.rows.append(
                DeltaRow(
                    chunker=key[0],
                    retriever=key[1],
                    k=cut,
                    baseline=previous[key],
                    current=current[key],
                )
            )
    comparison.removed = [a + " + " + b for a, b in sorted(set(previous) - set(current))]
    comparison.added = [a + " + " + b for a, b in sorted(set(current) - set(previous))]

    for key, label in (
        ("documents", "documents"),
        ("queries", "queries"),
        ("size", "chunk size"),
        ("overlap", "chunk overlap"),
    ):
        old = baseline.get(key)
        new = getattr(result, key)
        if old is not None and old != new:
            comparison.warnings.append(
                "baseline " + label + " " + str(old) + " != current " + str(new)
            )
    if not comparison.rows:
        raise ConfigError(
            "baseline and current sweep share no configuration at k=" + str(cut)
            + " - nothing to compare"
        )
    return comparison
