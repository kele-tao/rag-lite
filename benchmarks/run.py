"""Benchmark every retriever, on the demo set and on a synthetic 5 MB corpus.

Writes:
  docs/leaderboard.md      the quality leaderboard committed to the repo
  docs/benchmarks.md       the latency / size tables quoted by the README
  benchmarks/results.json  raw numbers for both of the above

Usage:
    python benchmarks/run.py [--bytes 5242880] [--queries 50]

Everything is generated locally from a fixed seed, so the numbers are
reproducible. Absolute timings depend on the machine, which is why the script
records the CPU count, the platform and the Python version alongside them.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rag_lite.cli import markdown_leaderboard  # noqa: E402
from rag_lite.corpus import Doc, load_docs, load_queries  # noqa: E402
from rag_lite.evaluate import make_index, run_sweep  # noqa: E402
from rag_lite.index import Index  # noqa: E402
from rag_lite.retrievers import RETRIEVER_NAMES, build_retriever  # noqa: E402

# Letter triples instead of English: the synthetic corpus must not accidentally
# share vocabulary with the demo docs, otherwise the index size numbers lie.
SYLLABLES = ["ka", "to", "ri", "mon", "sel", "var", "dun", "pex", "lom", "tir", "zan", "qui", "ber", "nor", "fal", "gim", "hos", "wel", "yar", "cet", "dov", "lun", "mip", "ran", "sov", "tul", "vex", "wob", "xen", "zil"]

LEXICAL = ("bm25", "tfidf")


def synthetic_corpus(target_bytes: int, seed: int = 5) -> list[Doc]:
    """Deterministic pseudo-documents whose total UTF-8 size reaches target_bytes."""
    rng = random.Random(seed)
    vocab = sorted(
        a + b + (c if rng.random() < 0.6 else "")
        for a in SYLLABLES
        for b in SYLLABLES
        for c in SYLLABLES[:6]
    )
    docs: list[Doc] = []
    size = 0
    index = 0
    while size < target_bytes:
        text = " ".join(rng.choice(vocab) for _ in range(60)) + "."
        docs.append(Doc(id="synthetic-" + str(index).zfill(5), title="synthetic", text=text))
        size += len(text.encode("utf-8"))
        index += 1
    return docs


def synthetic_queries(vocab: list[str], count: int, seed: int = 23) -> list[str]:
    rng = random.Random(seed)
    return [" ".join(rng.choice(vocab) for _ in range(3)) for _ in range(count)]


def vocab_of(docs: list[Doc]) -> list[str]:
    words: set[str] = set()
    for doc in docs[:400]:
        words.update(word for word in doc.text.split() if len(word) > 5)
    return sorted(words)


def latency_row(name: str, index, queries: list[str], init: float) -> dict:
    retriever = build_retriever(name, index)
    start = time.perf_counter()
    for query in queries:
        retriever.search(query, 10)
    total_ms = (time.perf_counter() - start) * 1000.0
    return {
        "retriever": name,
        "init_ms": round(init * 1000.0, 1),
        "ms_per_query": round(total_ms / len(queries), 3),
        "queries_per_second": round(len(queries) / (total_ms / 1000.0), 1),
    }


def measure(index, queries: list[str], names) -> list[dict]:
    rows = []
    for name in names:
        start = time.perf_counter()
        build_retriever(name, index)
        init = time.perf_counter() - start
        rows.append(latency_row(name, index, queries, init))
    return rows


def quality_section() -> dict:
    docs = load_docs(ROOT / "examples" / "docs.jsonl")
    queries = load_queries(ROOT / "examples" / "queries.jsonl")
    start = time.perf_counter()
    sweep = run_sweep(docs, queries, size=512, overlap=64)
    seconds = time.perf_counter() - start
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "leaderboard.md").write_text(
        markdown_leaderboard(sweep, k=5, metric="ndcg"), encoding="utf-8"
    )
    best = sweep.best(k=5, metric="ndcg")
    return {
        "documents": len(docs),
        "queries": len(queries),
        "configurations": len(sweep.rows),
        "sweep_seconds": round(seconds, 2),
        "best": best.row() if best else None,
        "rows": [row.row() for row in sweep.rows],
    }


def big_section(target_bytes: int, query_count: int) -> dict:
    docs = synthetic_corpus(target_bytes)
    corpus_bytes = sum(len(doc.text.encode("utf-8")) for doc in docs)
    vocab = vocab_of(docs)
    queries = synthetic_queries(vocab, query_count)
    start = time.perf_counter()
    index = make_index(docs, chunker="fixed", size=512, overlap=64)
    build_seconds = time.perf_counter() - start
    payload = index.dumps()
    tmp = ROOT / "benchmarks" / "big-index.tmp.json"
    start = time.perf_counter()
    index.save(tmp)
    save_seconds = time.perf_counter() - start
    start = time.perf_counter()
    reloaded = Index.load(tmp)
    load_seconds = time.perf_counter() - start
    tmp.unlink()
    return {
        "documents": len(docs),
        "corpus_bytes": corpus_bytes,
        "chunks": index.n_chunks,
        "vocabulary": index.vocab_size,
        "index_bytes": len(payload.encode("utf-8")),
        "build_seconds": round(build_seconds, 2),
        "save_seconds": round(save_seconds, 2),
        "load_seconds": round(load_seconds, 2),
        "chunks_after_reload": reloaded.n_chunks,
        "retrievers": measure(index, queries, LEXICAL),
        "queries": len(queries),
    }


def small_section() -> dict:
    docs = load_docs(ROOT / "examples" / "docs.jsonl")
    queries = load_queries(ROOT / "examples" / "queries.jsonl")
    index = make_index(docs, chunker="markdown", size=512, overlap=64)
    rows = measure(index, [query.text for query in queries], RETRIEVER_NAMES)
    return {"chunks": index.n_chunks, "queries": len(queries), "retrievers": rows}


def format_mb(size: int) -> str:
    return format(size / (1024 * 1024), ".2f") + " MB"


def render_markdown(payload: dict) -> str:
    big = payload["big"]
    small = payload["small"]
    lines = [
        "# rag-lite benchmarks",
        "",
        "Reproduce with: python benchmarks/run.py",
        "",
        "Machine: " + str(payload["machine"]["cpu_count"]) + " CPU(s), Python "
        + payload["machine"]["python"] + ", " + payload["machine"]["platform"],
        "",
        "## Synthetic corpus (" + format_mb(big["corpus_bytes"]) + ")",
        "",
        "| documents | chunks | vocabulary | index size | build | save | reload |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| " + str(big["documents"]) + " | " + str(big["chunks"]) + " | "
        + str(big["vocabulary"]) + " | " + format_mb(big["index_bytes"]) + " | "
        + str(big["build_seconds"]) + " s | " + str(big["save_seconds"]) + " s | "
        + str(big["load_seconds"]) + " s |",
        "",
        "## Search latency at k=10",
        "",
        "| retriever | corpus | init | ms/query | queries/s |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in big["retrievers"]:
        lines.append(
            "| " + row["retriever"] + " | " + format_mb(big["corpus_bytes"]) + ", "
            + str(big["chunks"]) + " chunks | " + str(row["init_ms"]) + " ms | "
            + str(row["ms_per_query"]) + " | " + str(row["queries_per_second"]) + " |"
        )
    for row in small["retrievers"]:
        lines.append(
            "| " + row["retriever"] + " | demo, " + str(small["chunks"]) + " chunks | "
            + str(row["init_ms"]) + " ms | " + str(row["ms_per_query"]) + " | "
            + str(row["queries_per_second"]) + " |"
        )
    lines += [
        "",
        "dense-lite is measured on the demo corpus only: fitting its projection costs",
        "O(chunks x dims x reduce), which is comfortable for thousands of chunks and",
        "deliberately not claimed for the 5 MB corpus.",
        "",
        "## Quality sweep (examples/)",
        "",
        "| documents | queries | configurations | wall clock |",
        "| ---: | ---: | ---: | ---: |",
        "| " + str(payload["quality"]["documents"]) + " | "
        + str(payload["quality"]["queries"]) + " | "
        + str(payload["quality"]["configurations"]) + " | "
        + str(payload["quality"]["sweep_seconds"]) + " s |",
        "",
        "Full leaderboard: docs/leaderboard.md",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="run the rag-lite benchmarks")
    parser.add_argument(
        "--bytes",
        type=int,
        default=5 * 1024 * 1024,
        help="target size of the synthetic corpus (default 5 MiB)",
    )
    parser.add_argument("--queries", type=int, default=50, help="synthetic query count")
    args = parser.parse_args(argv)
    payload = {
        "machine": {
            "python": platform.python_version(),
            "platform": platform.platform(terse=True),
            "cpu_count": os.cpu_count(),
        },
        "quality": quality_section(),
        "big": big_section(args.bytes, args.queries),
        "small": small_section(),
    }
    (ROOT / "benchmarks" / "results.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    report = ROOT / "docs" / "benchmarks.md"
    report.write_text(render_markdown(payload), encoding="utf-8")
    print(render_markdown(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
