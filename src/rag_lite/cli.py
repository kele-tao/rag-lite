"""Command line interface for rag-lite.

Exit codes
----------
0  success
1  a quality gate failed (--fail-under) or a query matched nothing under --require-hit
2  usage error: bad flags, malformed dataset, missing index
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .baseline import BaselineComparison, compare_with_baseline, load_baseline
from .corpus import chunk_docs, load_docs, load_queries, validate_gold
from .errors import ConfigError, DatasetError, RagLiteError
from .evaluate import (
    CHUNKER_NAMES,
    DEFAULT_KS,
    SWEEP_CHUNKERS,
    SWEEP_RETRIEVERS,
    SweepResult,
    evaluate_config,
    make_index,
    run_sweep,
)
from .explain import apply_reranker, explain_query
from .htmlreport import render_report
from .index import INDEX_FILE, Index, build_index
from .report import (
    Palette,
    comparison_report,
    eval_report_text,
    search_results,
    summary_lines,
    to_json,
    why_report,
)
from .rerank import RERANKER_HELP, RERANKER_NAMES
from .retrievers import FUSION_MODES, RETRIEVER_HELP, RETRIEVER_NAMES, build_retriever
from .tokenize import DEFAULT_ANALYZER

DEFAULT_INDEX_DIR = "rag-lite-index"
DEFAULT_DOCS = "docs.jsonl"
METRICS = ("recall", "precision", "mrr", "ndcg")
COLOR_MODES = ("auto", "always", "never")


def _split_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _ks(value: str) -> list[int]:
    try:
        cuts = [int(part) for part in _split_list(value)]
    except ValueError:
        raise argparse.ArgumentTypeError(
            "--k expects comma separated integers, e.g. 1,5,10"
        ) from None
    if not cuts:
        raise argparse.ArgumentTypeError("--k needs at least one cutoff")
    if any(cut <= 0 for cut in cuts):
        raise argparse.ArgumentTypeError("--k cutoffs must be positive")
    return sorted(set(cuts))


def _weights(value: str) -> tuple[float, float]:
    parts = _split_list(value)
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(
            "--weights expects two numbers, e.g. 1.0,0.5"
        ) from None
    if len(numbers) != 2:
        raise argparse.ArgumentTypeError("--weights expects exactly two values")
    if any(number < 0 for number in numbers) or sum(numbers) == 0:
        raise argparse.ArgumentTypeError("--weights must be non-negative and not all zero")
    return numbers[0], numbers[1]


def _auto_palette() -> Palette:
    if os.environ.get("FORCE_COLOR") or os.environ.get("CLICOLOR_FORCE"):
        return Palette(True)
    if os.environ.get("NO_COLOR"):
        return Palette(False)
    return Palette(bool(getattr(sys.stdout, "isatty", lambda: False)()))


def _palette(args: argparse.Namespace) -> Palette:
    mode = getattr(args, "color", "auto")
    if mode == "always":
        return Palette(True)
    if mode == "never":
        return Palette(False)
    return _auto_palette()


def _retriever_options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "k1": args.k1,
        "b": args.b,
        "dims": args.dims,
        "reduce": max(8, args.dims // 4),
        "seed": args.seed,
        "fuzzy_threshold": args.fuzzy_threshold,
        "fusion": args.fusion,
        "weights": (args.weights[0], args.weights[1]),
    }


def _load_index(args: argparse.Namespace) -> Index:
    target = Path(args.index)
    if target.is_dir() and not (target / INDEX_FILE).exists():
        raise ConfigError(
            "no index in " + str(target) + " - run: rag-lite build-index <docs.jsonl>"
        )
    return Index.load(target)


def _sibling_docs(queries_path: str) -> Path | None:
    candidate = Path(queries_path).parent / DEFAULT_DOCS
    return candidate if candidate.exists() else None


def _resolve_docs(args: argparse.Namespace) -> str:
    if args.docs:
        return args.docs
    sibling = _sibling_docs(args.queries)
    if sibling is not None:
        return str(sibling)
    raise ConfigError(
        "cannot find documents for " + str(args.queries) + ": pass --docs <corpus.jsonl> "
        "or place " + DEFAULT_DOCS + " next to the queries file"
    )


def cmd_build_index(args: argparse.Namespace) -> int:
    docs = load_docs(args.corpus)
    chunks = chunk_docs(docs, strategy=args.chunk, size=args.size, overlap=args.overlap)
    if not chunks:
        raise DatasetError("chunking produced no chunks - check that documents contain text")
    index = build_index(
        chunks,
        DEFAULT_ANALYZER,
        meta={
            "chunker": args.chunk,
            "size": args.size,
            "overlap": args.overlap,
            "documents": len(docs),
        },
    )
    target = index.save(args.out)
    palette = _palette(args)
    if args.json:
        payload = index.stats()
        payload.update(
            {
                "index": str(target),
                "chunker": args.chunk,
                "size": args.size,
                "overlap": args.overlap,
                "bytes": target.stat().st_size,
                "documents": len(docs),
            }
        )
        sys.stdout.write(to_json(payload))
        return 0
    stats = [
        ("documents", len(docs)),
        ("chunks", len(chunks)),
        ("vocabulary", index.vocab_size),
        ("postings", sum(len(p) for p in index.postings.values())),
        ("avg chunk chars", round(sum(len(c.text) for c in chunks) / len(chunks), 1)),
        ("chunker", args.chunk + " (" + str(args.size) + "/" + str(args.overlap) + ")"),
        ("index file", str(target) + "  " + str(target.stat().st_size) + " bytes"),
    ]
    width = max(len(label) for label, _ in stats)
    print(palette.head("rag-lite build-index"))
    for label, value in stats:
        print("  " + palette.dim(label.ljust(width)) + "  " + str(value))
    print()
    print(
        palette.ok("indexed")
        + " - try: rag-lite search \"your question\" --index " + str(args.out)
    )
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    index = _load_index(args)
    query = " ".join(args.query).strip()
    if not query:
        raise ConfigError("search needs a non-empty query")
    options = _retriever_options(args)
    retriever = build_retriever(args.retriever, index, **options)
    start = time.perf_counter()
    hits = retriever.search(query, max(1, args.k))
    elapsed = (time.perf_counter() - start) * 1000.0
    explanation: list[str] = []
    if args.rerank:
        hits, explanation = apply_reranker(
            index,
            args.retriever,
            query,
            max(1, args.k),
            args.rerank,
            depth=max(50, args.k),
            **{**options, "mmr_lambda": args.mmr_lambda},
        )
    palette = _palette(args)
    label = args.retriever + ("+" + args.rerank if args.rerank else "")
    if args.json:
        payload = {
            "query": query,
            "retriever": args.retriever,
            "reranker": args.rerank,
            "k": args.k,
            "elapsed_ms": round(elapsed, 3),
            "hits": [hit.to_dict() for hit in hits],
        }
        if explanation:
            payload["rerank_notes"] = explanation
        sys.stdout.write(to_json(payload))
        return 0
    print(search_results(query, hits, palette, elapsed_ms=elapsed, retriever=label))
    if explanation:
        print()
        for note in explanation:
            print(palette.dim("  rerank: " + note))
    if args.require_hit and not hits:
        sys.stderr.write("error: no hits for " + repr(query) + " (--require-hit)\n")
        return 1
    return 0


def cmd_why(args: argparse.Namespace) -> int:
    index = _load_index(args)
    query = " ".join(args.query).strip()
    if not query:
        raise ConfigError("why needs a non-empty query")
    explanations = explain_query(index, query, k=max(1, args.k), k1=args.k1, b=args.b)
    palette = _palette(args)
    if args.json:
        sys.stdout.write(
            to_json(
                {
                    "query": query,
                    "k1": args.k1,
                    "b": args.b,
                    "chunks": [explanation.as_dict() for explanation in explanations],
                }
            )
        )
        return 0
    print(why_report(query, explanations, palette, k1=args.k1, b=args.b))
    return 0
def markdown_leaderboard(result: SweepResult, k: int, metric: str) -> str:
    """Markdown version of the leaderboard, committed as docs/leaderboard.md."""
    ranked = result.ranked(k, metric)
    lines = [
        "# rag-lite leaderboard",
        "",
        "Generated by benchmarks/run.py from examples/docs.jsonl ("
        + str(result.documents) + " documents) and examples/queries.jsonl ("
        + str(result.queries) + " queries), chunk size " + str(result.size) + "/"
        + str(result.overlap) + ". Ranked by " + metric + "@" + str(k) + ".",
        "",
        "| # | chunker | retriever | k | recall | precision | mrr | ndcg | p50 ms | p95 ms |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for position, row in enumerate(ranked, 1):
        cells = [
            str(position),
            row.chunker,
            row.retriever,
            str(row.k),
            format(row.recall, ".3f"),
            format(row.precision, ".3f"),
            format(row.mrr, ".3f"),
            format(row.ndcg, ".3f"),
            format(row.p50_ms, ".2f"),
            format(row.p95_ms, ".2f"),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Reproduce with: python benchmarks/run.py")
    lines.append("")
    return "\n".join(lines)


def _run_evaluation(args: argparse.Namespace):
    docs_path = _resolve_docs(args)
    docs = load_docs(docs_path)
    queries = load_queries(args.queries)
    validate_gold(docs, queries)
    chunkers = _split_list(args.chunk)
    retrievers = _split_list(args.retriever)
    if not args.sweep:
        chunkers = chunkers[:1]
        retrievers = retrievers[:1]
    for name in chunkers:
        if name not in CHUNKER_NAMES:
            raise ConfigError(
                "unknown chunker " + repr(name) + " (choose from " + ", ".join(CHUNKER_NAMES) + ")"
            )
    for name in retrievers:
        if name not in RETRIEVER_NAMES:
            raise ConfigError(
                "unknown retriever " + repr(name) + " (choose from "
                + ", ".join(RETRIEVER_NAMES) + ")"
            )
    if args.sweep:
        return (
            run_sweep(
                docs,
                queries,
                chunkers=chunkers,
                retrievers=retrievers,
                ks=args.k,
                size=args.size,
                overlap=args.overlap,
                retriever_options=_retriever_options(args),
            ),
            docs_path,
            docs,
            queries,
        )
    index = make_index(docs, chunker=chunkers[0], size=args.size, overlap=args.overlap)
    report = evaluate_config(
        index, queries, retrievers[0], ks=args.k, retriever_options=_retriever_options(args)
    )
    result = SweepResult(
        rows=report.summaries,
        chunkers=(chunkers[0],),
        retrievers=(retrievers[0],),
        ks=tuple(args.k),
        size=args.size,
        overlap=args.overlap,
        documents=len(docs),
        queries=len(queries),
    )
    return result, docs_path, docs, queries


def _write_if_requested(path: str | None, text: str) -> None:
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _emit_artifacts(
    args: argparse.Namespace, result: SweepResult, k: int, metric: str, palette: Palette
) -> None:
    written: list[str] = []
    html_path = getattr(args, "html", None)
    if html_path and html_path != args.out:
        _write_if_requested(html_path, render_report(result, k=k, metric=metric))
        written.append(html_path)
    md_path = getattr(args, "md", None)
    if md_path:
        _write_if_requested(md_path, markdown_leaderboard(result, k, metric))
        written.append(md_path)
    json_path = getattr(args, "json_out", None)
    if json_path:
        _write_if_requested(json_path, to_json(result.to_dict()))
        written.append(json_path)
    for path in written:
        print(palette.dim("wrote " + str(path)), file=sys.stderr)


def cmd_evaluate(args: argparse.Namespace) -> int:
    result, docs_path, docs, queries = _run_evaluation(args)
    palette = _palette(args)
    k = args.k[-1] if args.k else 5
    metric = args.metric
    best = result.best(k=k, metric=metric)
    comparison: BaselineComparison | None = None
    baseline_path = getattr(args, "baseline", None)
    if baseline_path:
        comparison = compare_with_baseline(
            result,
            load_baseline(baseline_path),
            metric=metric,
            k=k,
            max_drop=args.max_drop,
            source=baseline_path,
        )
    if args.json:
        payload = result.to_dict()
        payload["docs"] = str(docs_path)
        payload["best"] = best.row() if best else None
        if comparison is not None:
            payload["baseline"] = comparison.to_dict()
        sys.stdout.write(to_json(payload))
    else:
        print(
            palette.head("rag-lite evaluate")
            + palette.dim(
                "  " + str(len(docs)) + " docs  |  " + str(len(queries)) + " queries  |  "
                + str(len(result.rows)) + " configurations  |  chunk "
                + str(args.size) + "/" + str(args.overlap)
            )
        )
        print()
        if args.sweep:
            print(eval_report_text(result, palette, k=k, metric=metric, top=args.top))
        else:
            print(summary_lines(result.rows, palette))
            if best is not None:
                print()
                print(
                    palette.ok("best: ")
                    + best.chunker + " + " + best.retriever
                    + "  " + metric + "@" + str(k) + "=" + format(getattr(best, metric), ".4f")
                )
        if comparison is not None:
            print()
            print(comparison_report(comparison, palette))
    _emit_artifacts(args, result, k, metric, palette)
    if comparison is not None and comparison.failed:
        return 1
    if best is not None and args.fail_under is not None:
        value = getattr(best, metric)
        if value < args.fail_under:
            print(
                palette.bad(
                    "gate failed: best " + metric + "@" + str(k) + " "
                    + format(value, ".4f") + " < required " + format(args.fail_under, ".4f")
                ),
                file=sys.stderr,
            )
            return 1
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    if args.format != "html":
        raise ConfigError("report currently supports --format html")
    # A report is a leaderboard, so it always evaluates the full grid.
    args.sweep = True
    result, _docs_path, docs, queries = _run_evaluation(args)
    palette = _palette(args)
    k = args.k[-1] if args.k else 5
    path = Path(args.out)
    _write_if_requested(
        str(path), render_report(result, k=k, metric=args.metric, title=args.title)
    )
    print(
        palette.ok("wrote ") + str(path) + palette.dim(
            " (" + str(path.stat().st_size) + " bytes, " + str(len(result.rows))
            + " configurations, " + str(len(docs)) + " docs, " + str(len(queries)) + " queries)"
        )
    )
    return 0


def cmd_chunk(args: argparse.Namespace) -> int:
    docs = load_docs(args.corpus)
    chunks = chunk_docs(docs, strategy=args.chunk, size=args.size, overlap=args.overlap)
    palette = _palette(args)
    if args.json:
        sys.stdout.write(
            to_json(
                {
                    "chunker": args.chunk,
                    "size": args.size,
                    "overlap": args.overlap,
                    "documents": len(docs),
                    "chunks": [
                        {
                            "id": c.id,
                            "doc_id": c.doc_id,
                            "heading": c.heading,
                            "chars": len(c.text),
                            "text": c.text,
                        }
                        for c in chunks
                    ],
                }
            )
        )
        return 0
    print(
        palette.head("rag-lite chunk")
        + palette.dim(
            "  " + str(len(docs)) + " docs -> " + str(len(chunks)) + " chunks  |  "
            + args.chunk + " " + str(args.size) + "/" + str(args.overlap)
        )
    )
    print()
    for position, chunk in enumerate(chunks[: args.top], 1):
        label = chunk.heading or chunk.title
        preview = " ".join(chunk.text.split())
        while preview.startswith("#"):
            preview = preview.lstrip("#").lstrip()
        if len(preview) > 110:
            preview = preview[:109] + "..."
        print(
            palette.bold(str(position).rjust(2) + ". ")
            + palette.accent(chunk.id)
            + palette.dim("  " + str(len(chunk.text)) + " chars")
        )
        print("    " + palette.dim("[" + label + "] ") + preview)
    if len(chunks) > args.top:
        print(palette.dim("  ... " + str(len(chunks) - args.top) + " more chunks"))
    return 0

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-lite",
        description="Measure retrieval quality instead of guessing: BM25, TF-IDF, "
        "hashed-dense and hybrid retrievers, 4 chunkers, 5 metrics, a sweep leaderboard.",
        epilog=(
            "examples:\n"
            "  rag-lite build-index examples/docs.jsonl --chunk markdown --out .tmp-index\n"
            '  rag-lite search "how do refunds work" --index .tmp-index --k 3\n'
            "  rag-lite evaluate examples/queries.jsonl --sweep\n"
            "  rag-lite report examples/queries.jsonl --out report.html\n"
            "\nexit codes: 0 ok, 1 gate failed, 2 usage error\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version="rag-lite " + __version__)
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--color",
            choices=COLOR_MODES,
            default="auto",
            help="colourise output (default: auto - TTY or FORCE_COLOR)",
        )

    def add_retriever_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--k1", type=float, default=1.2, help="BM25 k1 (default 1.2)")
        p.add_argument("--b", type=float, default=0.75, help="BM25 b (default 0.75)")
        p.add_argument(
            "--dims", type=int, default=256, help="dense-lite hash dimensions (default 256)"
        )
        p.add_argument("--seed", type=int, default=7, help="dense-lite projection seed")
        p.add_argument(
            "--fuzzy-threshold",
            type=float,
            default=0.30,
            help="trigram Dice threshold for fuzzy (default 0.30)",
        )
        p.add_argument(
            "--fusion", choices=FUSION_MODES, default="rrf", help="hybrid fusion rule (rrf)"
        )
        p.add_argument(
            "--weights", type=_weights, default=(1.0, 1.0), help="hybrid weights, e.g. 1.0,0.5"
        )

    def add_eval_options(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--docs",
            default=None,
            help="corpus JSONL (default: docs.jsonl next to the queries file)",
        )
        p.add_argument(
            "--chunk",
            default=",".join(SWEEP_CHUNKERS),
            help="chunker(s), comma separated: " + ", ".join(CHUNKER_NAMES),
        )
        p.add_argument(
            "--retriever",
            default=",".join(SWEEP_RETRIEVERS),
            help="retriever(s), comma separated: " + ", ".join(RETRIEVER_NAMES),
        )
        p.add_argument("--size", type=int, default=512, help="chunk size in characters")
        p.add_argument("--overlap", type=int, default=64, help="chunk overlap in characters")
        p.add_argument("--k", type=_ks, default=list(DEFAULT_KS), help="cutoffs (default 1,5,10)")
        p.add_argument(
            "--metric",
            choices=METRICS,
            default="ndcg",
            help="ranking metric for the leaderboard (default ndcg)",
        )
        p.add_argument(
            "--sweep", action="store_true", help="evaluate the full chunker x retriever grid"
        )
        p.add_argument(
            "--fail-under",
            type=float,
            default=None,
            help="exit 1 when the best score is below this value",
        )
        p.add_argument("--top", type=int, default=12, help="leaderboard rows to show")
        p.add_argument("--json", action="store_true", help="machine-readable output")
        p.add_argument("--md", default=None, help="also write a markdown leaderboard here")
        p.add_argument(
            "--json-out", default=None, help="also write the raw JSON result to this path"
        )
        p.add_argument("--html", default=None, help="also write a self-contained HTML report")
        add_retriever_options(p)

    p_build = sub.add_parser(
        "build-index",
        help="chunk a corpus and persist an index",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  rag-lite build-index examples/docs.jsonl --chunk markdown --out .tmp-index\n"
        ),
    )
    p_build.add_argument("corpus", help="documents JSONL: id/title/text per line")
    p_build.add_argument(
        "--chunk", default="fixed", choices=list(CHUNKER_NAMES), help="chunking strategy"
    )
    p_build.add_argument("--size", type=int, default=512, help="chunk size in characters")
    p_build.add_argument("--overlap", type=int, default=64, help="chunk overlap in characters")
    p_build.add_argument("--out", default=DEFAULT_INDEX_DIR, help="index directory")
    p_build.add_argument("--json", action="store_true", help="machine-readable output")
    add_common(p_build)
    p_build.set_defaults(func=cmd_build_index)

    p_search = sub.add_parser(
        "search",
        help="rank chunks for a query",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            '  rag-lite search "how do refunds work" --index .tmp-index --k 3\n'
            '  rag-lite search "refund window" --index .tmp-index --retriever hybrid\n'
            '  rag-lite search "refund window" --index .tmp-index --rerank proximity\n'
        ),
    )
    p_search.add_argument("query", nargs="+", help="query terms")
    p_search.add_argument("--index", default=DEFAULT_INDEX_DIR, help="index directory")
    p_search.add_argument("--k", type=int, default=5, help="number of hits (default 5)")
    p_search.add_argument(
        "--retriever",
        default="bm25",
        choices=list(RETRIEVER_NAMES),
        help="retriever (default bm25)",
    )
    p_search.add_argument(
        "--rerank",
        default=None,
        choices=list(RERANKER_NAMES),
        help="second-stage reranker: " + ", ".join(RERANKER_NAMES),
    )
    p_search.add_argument(
        "--mmr-lambda", type=float, default=0.7, help="MMR relevance/diversity tradeoff"
    )
    p_search.add_argument(
        "--require-hit", action="store_true", help="exit 1 when the query matches nothing"
    )
    p_search.add_argument("--json", action="store_true", help="machine-readable output")
    add_retriever_options(p_search)
    add_common(p_search)
    p_search.set_defaults(func=cmd_search)

    p_why = sub.add_parser(
        "why",
        help="show per-term BM25 contributions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='examples:\n  rag-lite why "refund window" --index .tmp-index --k 2\n',
    )
    p_why.add_argument("query", nargs="+", help="query terms")
    p_why.add_argument("--index", default=DEFAULT_INDEX_DIR, help="index directory")
    p_why.add_argument("--k", type=int, default=3, help="chunks to explain (default 3)")
    p_why.add_argument("--k1", type=float, default=1.2, help="BM25 k1")
    p_why.add_argument("--b", type=float, default=0.75, help="BM25 b")
    p_why.add_argument("--json", action="store_true", help="machine-readable output")
    add_common(p_why)
    p_why.set_defaults(func=cmd_why)

    p_eval = sub.add_parser(
        "evaluate",
        help="score retrievers against a gold query set (--sweep for the grid)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  rag-lite evaluate examples/queries.jsonl --sweep\n"
            "  rag-lite evaluate examples/queries.jsonl --sweep --chunk fixed --retriever bm25\n"
            "  rag-lite evaluate examples/queries.jsonl --sweep --json-out base.json\n"
            "  rag-lite evaluate examples/queries.jsonl --sweep --baseline base.json --max-drop 0.01\n"
        ),
    )
    p_eval.add_argument("queries", help="queries JSONL: id/text/gold per line")
    add_eval_options(p_eval)
    p_eval.add_argument(
        "--baseline",
        default=None,
        help="compare against a sweep saved with --json-out; exit 1 on a regression",
    )
    p_eval.add_argument(
        "--max-drop",
        type=float,
        default=0.01,
        help="largest per-configuration drop tolerated against --baseline (default 0.01)",
    )
    add_common(p_eval)
    p_eval.set_defaults(func=cmd_evaluate)

    p_report = sub.add_parser(
        "report",
        help="run a sweep and write a self-contained HTML report",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  rag-lite report examples/queries.jsonl --out report.html\n"
            "  rag-lite report examples/queries.jsonl --metric recall --out report.html\n"
        ),
    )
    p_report.add_argument("queries", help="queries JSONL: id/text/gold per line")
    add_eval_options(p_report)
    p_report.add_argument("--out", default="report.html", help="output HTML path")
    p_report.add_argument("--format", default="html", choices=["html"], help="report format")
    p_report.add_argument(
        "--title", default="rag-lite retrieval leaderboard", help="report title"
    )
    add_common(p_report)
    p_report.set_defaults(func=cmd_report)

    p_chunk = sub.add_parser(
        "chunk",
        help="inspect how a corpus is chunked",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n  rag-lite chunk examples/docs.jsonl --chunk markdown --top 5\n",
    )
    p_chunk.add_argument("corpus", help="documents JSONL")
    p_chunk.add_argument(
        "--chunk", default="markdown", choices=list(CHUNKER_NAMES), help="chunking strategy"
    )
    p_chunk.add_argument("--size", type=int, default=512, help="chunk size in characters")
    p_chunk.add_argument("--overlap", type=int, default=64, help="chunk overlap in characters")
    p_chunk.add_argument("--top", type=int, default=8, help="chunks to show")
    p_chunk.add_argument("--json", action="store_true", help="machine-readable output")
    add_common(p_chunk)
    p_chunk.set_defaults(func=cmd_chunk)

    return parser


def describe(palette: Palette | None = None) -> str:
    """Text printed by bare rag-lite: what it does, in one screen."""
    palette = palette or Palette(False)
    lines = [
        palette.head("rag-lite " + __version__)
        + palette.dim("  - retrieval evaluation you can actually trust"),
        "",
        palette.head("usage") + palette.dim("  rag-lite <command> [options]"),
        "",
        palette.head("commands"),
    ]
    for name, summary in (
        ("build-index <docs.jsonl>", "chunk a corpus and persist an index"),
        ("search <query>", "rank chunks with any retriever"),
        ("why <query>", "per-term BM25 score contributions"),
        ("evaluate <queries.jsonl>", "recall/precision/MRR/nDCG; --sweep for the grid"),
        ("report <queries.jsonl>", "self-contained HTML leaderboard (interactive)"),
        ("chunk <docs.jsonl>", "inspect chunk boundaries"),
    ):
        lines.append("  " + palette.accent(name.ljust(25)) + summary)
    lines.append("")
    lines.append(palette.head("retrievers"))
    for name in RETRIEVER_NAMES:
        lines.append("  " + name.ljust(11) + palette.dim(RETRIEVER_HELP[name]))
    lines.append(palette.head("rerankers"))
    for name in RERANKER_NAMES:
        lines.append("  " + name.ljust(11) + palette.dim(RERANKER_HELP[name]))
    lines.append(palette.head("chunkers") + "  " + ", ".join(CHUNKER_NAMES))
    lines += [
        "",
        palette.head("quick start"),
        "  rag-lite build-index examples/docs.jsonl --chunk markdown --out .tmp-index",
        '  rag-lite search "how do refunds work" --index .tmp-index --k 3',
        '  rag-lite why "refund window" --index .tmp-index --k 2',
        "  rag-lite evaluate examples/queries.jsonl --sweep",
        "  rag-lite report examples/queries.jsonl --out report.html",
        "",
        palette.dim("Run: rag-lite <command> --help   |   docs: https://github.com/kele-tao/rag-lite"),
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not argv:
        print(describe(_auto_palette()))
        return 0
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        print(describe(_auto_palette()))
        return 0
    try:
        return int(args.func(args))
    except RagLiteError as error:
        sys.stderr.write("error: " + str(error) + "\n")
        return 2
    except ValueError as error:
        sys.stderr.write("error: " + str(error) + "\n")
        return 2
    except KeyboardInterrupt:
        sys.stderr.write("interrupted\n")
        return 130
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
