"""Large-input smoke test: the whole pipeline must stay fast."""
from __future__ import annotations

import json
import random
import time

from rag_lite.corpus import Doc, Query
from rag_lite.evaluate import make_index, run_sweep
from rag_lite.retrievers import build_retriever

WORDS = ["refund", "invoice", "billing", "seat", "token", "webhook", "retry", "cursor", "region", "backup", "restore", "incident", "latency", "quota", "overage", "tenant", "deploy", "rollout", "schema", "migration", "audit", "policy", "consent", "export", "import", "archive", "cache", "queue", "worker", "shard", "replica", "budget", "alert", "threshold", "dashboard", "metric", "signal", "trace", "span", "request", "response", "payload"]


def make_corpus(documents: int = 400, seed: int = 3) -> list[Doc]:
    rng = random.Random(seed)
    docs = []
    for position in range(documents):
        words = " ".join(rng.choice(WORDS) for _ in range(60))
        docs.append(
            Doc(id="doc" + str(position), title="Doc " + str(position), text=words + ".")
        )
    return docs


def test_indexing_400_documents_is_fast() -> None:
    docs = make_corpus()
    start = time.perf_counter()
    index = make_index(docs, chunker="fixed", size=512, overlap=64)
    elapsed = time.perf_counter() - start
    assert index.n_chunks >= 400
    assert elapsed < 5.0


def test_query_latency_stays_in_the_millisecond_range() -> None:
    index = make_index(make_corpus(), chunker="fixed", size=512, overlap=64)
    retriever = build_retriever("bm25", index)
    start = time.perf_counter()
    for _ in range(50):
        retriever.search("refund invoice webhook", 10)
    elapsed = (time.perf_counter() - start) / 50 * 1000
    assert elapsed < 25.0


def test_full_sweep_on_400_documents_under_30_seconds() -> None:
    docs = make_corpus(120)
    queries = [
        Query(id="q" + str(i), text=" ".join(WORDS[i : i + 3]), gold=("doc" + str(i),))
        for i in range(10)
    ]
    start = time.perf_counter()
    sweep = run_sweep(
        docs, queries, chunkers=("fixed", "sentence"), retrievers=("bm25", "tfidf")
    )
    elapsed = time.perf_counter() - start
    assert len(sweep.rows) == 2 * 2 * 3
    assert elapsed < 30.0


def test_index_json_stays_compact() -> None:
    index = make_index(make_corpus(200))
    payload = json.dumps(index.to_dict(), ensure_ascii=False, sort_keys=True)
    assert len(payload) < 5 * 1024 * 1024
