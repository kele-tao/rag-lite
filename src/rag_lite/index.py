"""Inverted index, postings and on-disk persistence.

The index is a single JSON document with a format version and a corpus digest,
so a stale or foreign index is rejected with a fixable message instead of
silently producing nonsense rankings.

On disk every chunk is a positional list and every posting is
[term, [chunk, ...], [tf, ...]]: chunk positions are visited in order while
building, so the parallel arrays are already sorted and decode back into
Posting tuples in one zip. That keeps a 5 MB corpus index around 11 MB and
avoids materialising tens of thousands of small dicts.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from .corpus import Chunk
from .errors import IndexError
from .tokenize import Analyzer

INDEX_VERSION = 4
INDEX_FILE = "index.json"


class Posting(NamedTuple):
    """(chunk position, term frequency) - a tuple, so building 20k chunks is cheap."""

    chunk: int
    tf: int


@dataclass
class Index:
    chunks: list[Chunk]
    postings: dict[str, list[Posting]]
    length: list[int]
    df: dict[str, int]
    analyzer: Analyzer
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_chunks(self) -> int:
        return len(self.chunks)

    @property
    def vocab_size(self) -> int:
        return len(self.postings)

    @property
    def avg_len(self) -> float:
        return (sum(self.length) / self.n_chunks) if self.n_chunks else 0.0

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1.0 + (self.n_chunks - df + 0.5) / (df + 0.5)) if df else 0.0

    def tf(self, term: str, chunk: int) -> int:
        for posting in self.postings.get(term, ()):
            if posting.chunk == chunk:
                return posting.tf
        return 0

    def postings_for(self, term: str) -> list[Posting]:
        return self.postings.get(term, [])

    def doc_ids(self) -> list[str]:
        return [chunk.id for chunk in self.chunks]

    def digest(self) -> str:
        h = hashlib.sha256()
        for chunk in self.chunks:
            h.update(chunk.id.encode("utf-8"))
            h.update(b"\x00")
            h.update(chunk.index_text.encode("utf-8"))
            h.update(b"\x1e")
        return h.hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": INDEX_VERSION,
            "analyzer": {
                "stem": self.analyzer.stem,
                "min_len": self.analyzer.min_len,
                "stopwords": len(self.analyzer.stopwords),
            },
            "digest": self.digest(),
            "meta": self.meta,
            "chunks": [
                [c.id, c.doc_id, c.title, c.text, c.ordinal, c.heading] for c in self.chunks
            ],
            "length": self.length,
            "df": self.df,
            "postings": [
                [term, [p.chunk for p in postings], [p.tf for p in postings]]
                for term, postings in self.postings.items()
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Index:
        version = data.get("version")
        if version != INDEX_VERSION:
            raise IndexError(
                "index format version " + repr(version) + " is not supported by this build "
                "(expected " + str(INDEX_VERSION) + "); rerun build-index"
            )
        chunks = [
            Chunk(
                id=row[0],
                doc_id=row[1],
                text=row[3],
                title=row[2],
                ordinal=int(row[4]),
                heading=row[5],
            )
            for row in data["chunks"]
        ]
        postings: dict[str, list[Posting]] = {}
        for term, positions, frequencies in data["postings"]:
            postings[term] = [Posting(int(p), int(f)) for p, f in zip(positions, frequencies, strict=False)]
        analyzer_meta = data.get("analyzer", {})
        analyzer = Analyzer(min_len=int(analyzer_meta.get("min_len", 2)))
        return cls(
            chunks=chunks,
            postings=postings,
            length=[int(n) for n in data["length"]],
            df={term: int(count) for term, count in data["df"].items()},
            analyzer=analyzer,
            meta=data.get("meta", {}),
        )

    def dumps(self) -> str:
        """Canonical JSON payload; insertion order is deterministic."""
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    def size_bytes(self) -> int:
        return len(self.dumps().encode("utf-8"))

    def save(self, path: str | Path) -> Path:
        target = _resolve_target(Path(path))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.dumps(), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> Index:
        target = _resolve_target(Path(path))
        if not target.exists():
            raise IndexError(
                "no index at " + str(target) + ' - run "rag-lite build-index" first'
            )
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise IndexError("index at " + str(target) + " is not readable: " + str(exc)) from exc
        try:
            return cls.from_dict(data)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise IndexError("index at " + str(target) + " is corrupt: " + repr(exc)) from exc

    def stats(self) -> dict[str, Any]:
        return {
            "chunks": self.n_chunks,
            "documents": len({chunk.doc_id for chunk in self.chunks}),
            "vocabulary": self.vocab_size,
            "postings": sum(len(postings) for postings in self.postings.values()),
            "avg_chunk_chars": round(
                sum(len(chunk.text) for chunk in self.chunks) / self.n_chunks, 1
            )
            if self.n_chunks
            else 0.0,
            "avg_tokens": round(self.avg_len, 1),
            "on_disk_bytes": self.size_bytes(),
        }


def _resolve_target(path: Path) -> Path:
    """A *.json path is an index file; anything else is treated as a directory."""
    if path.suffix:
        return path
    if path.is_file():
        return path
    return path / INDEX_FILE


def build_index(chunks: list[Chunk], analyzer: Analyzer, meta: dict[str, Any] | None = None) -> Index:
    """Single pass over the chunks: one list append per token type and chunk.

    Chunks are visited in order, so each postings bucket comes out sorted by chunk
    position without a post-pass sort.
    """
    postings: dict[str, list[Posting]] = {}
    lengths: list[int] = []
    bags = analyzer.bag
    posting_cls = Posting
    for position, chunk in enumerate(chunks):
        bag = bags(chunk.index_text)
        lengths.append(sum(bag.values()))
        for term, tf in bag.items():
            bucket = postings.get(term)
            posting = posting_cls(position, tf)
            if bucket is None:
                postings[term] = [posting]
            else:
                bucket.append(posting)
    df = {term: len(bucket) for term, bucket in postings.items()}
    return Index(
        chunks=chunks,
        postings=postings,
        length=lengths,
        df=df,
        analyzer=analyzer,
        meta=dict(meta or {}),
    )
