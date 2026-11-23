"""Dataset loading, validation and chunking for rag-lite.

Formats
-------
docs.jsonl     one JSON object per line: {"id", "title", "text", "metadata"?}
queries.jsonl  one JSON object per line: {"id", "text", "gold": ["doc-id", ...]}

Both loaders fail loudly with file:line context instead of raising KeyError.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import DatasetError, RagLiteError


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    gold: tuple[str, ...]


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str
    title: str
    ordinal: int
    heading: str = ""

    @property
    def index_text(self) -> str:
        """Text fed to retrievers: heading first so section names are searchable."""
        if self.heading:
            return self.heading + "\n" + self.text
        return self.text


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    try:
        handle = path.open("r", encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise RagLiteError("file not found: " + str(path)) from exc
    except IsADirectoryError as exc:
        raise RagLiteError("expected a file, got a directory: " + str(path)) from exc
    with handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(
                    str(path) + ":" + str(lineno) + ": invalid JSON (" + exc.msg + ")"
                ) from exc
            if not isinstance(obj, dict):
                raise DatasetError(
                    str(path) + ":" + str(lineno) + ": expected a JSON object, got "
                    + type(obj).__name__
                )
            yield lineno, obj


def load_docs(path: str | Path) -> list[Doc]:
    path = Path(path)
    docs: list[Doc] = []
    seen: dict[str, int] = {}
    for lineno, obj in iter_jsonl(path):
        doc = _doc_from_obj(obj, path, lineno)
        if doc.id in seen:
            raise DatasetError(
                str(path) + ":" + str(lineno) + ": duplicate document id " + repr(doc.id)
                + " (first seen on line " + str(seen[doc.id]) + ")"
            )
        seen[doc.id] = lineno
        docs.append(doc)
    if not docs:
        raise DatasetError("no documents found in " + str(path) + " (expected JSONL)")
    return docs


def _doc_from_obj(obj: Mapping[str, Any], path: Path, lineno: int) -> Doc:
    where = str(path) + ":" + str(lineno)
    doc_id = obj.get("id")
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise DatasetError(where + ": document needs a non-empty string \"id\"")
    text = obj.get("text")
    if not isinstance(text, str) or not text.strip():
        raise DatasetError(where + ": document " + repr(doc_id) + " needs non-empty \"text\"")
    title = obj.get("title")
    if title is None:
        title = text.strip().splitlines()[0][:80]
    elif not isinstance(title, str):
        raise DatasetError(where + ": \"title\" must be a string")
    metadata = obj.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise DatasetError(where + ": \"metadata\" must be an object")
    return Doc(id=doc_id.strip(), title=title.strip(), text=text, metadata=metadata)


def load_queries(path: str | Path) -> list[Query]:
    path = Path(path)
    queries: list[Query] = []
    seen: dict[str, int] = {}
    for lineno, obj in iter_jsonl(path):
        query = _query_from_obj(obj, path, lineno)
        if query.id in seen:
            raise DatasetError(
                str(path) + ":" + str(lineno) + ": duplicate query id " + repr(query.id)
            )
        seen[query.id] = lineno
        queries.append(query)
    if not queries:
        raise DatasetError("no queries found in " + str(path) + " (expected JSONL)")
    return queries


def _query_from_obj(obj: Mapping[str, Any], path: Path, lineno: int) -> Query:
    where = str(path) + ":" + str(lineno)
    query_text = obj.get("text") or obj.get("query")
    if not isinstance(query_text, str) or not query_text.strip():
        raise DatasetError(where + ": query needs a non-empty string \"text\"")
    query_id = obj.get("id") or ("q" + str(lineno))
    if not isinstance(query_id, str):
        raise DatasetError(where + ": \"id\" must be a string")
    gold = obj.get("gold", obj.get("relevant", obj.get("gold_ids")))
    if gold is None:
        raise DatasetError(
            where + ": query " + repr(query_id) + " needs a \"gold\" list of document ids"
        )
    if not isinstance(gold, list) or not all(isinstance(g, str) for g in gold):
        raise DatasetError(where + ": \"gold\" must be a list of strings")
    if not gold:
        raise DatasetError(where + ": query " + repr(query_id) + " has an empty \"gold\" list")
    return Query(id=query_id.strip(), text=query_text.strip(), gold=tuple(gold))


def validate_gold(docs: Sequence[Doc], queries: Sequence[Query]) -> None:
    known = {doc.id for doc in docs}
    unknown: list[str] = []
    for query in queries:
        for gold_id in query.gold:
            if gold_id not in known:
                unknown.append(query.id + " -> " + gold_id)
    if unknown:
        shown = ", ".join(unknown[:8])
        more = "" if len(unknown) <= 8 else ", ... (" + str(len(unknown) - 8) + " more)"
        raise DatasetError("gold ids not present in the corpus: " + shown + more)


def chunk_docs(
    docs: Iterable[Doc],
    strategy: str = "fixed",
    size: int = 512,
    overlap: int = 64,
    max_chunks: int = 0,
) -> list[Chunk]:
    """Chunk every document with the named strategy (see chunkers module)."""
    from . import chunkers

    fn = chunkers.get_chunker(strategy)
    chunks: list[Chunk] = []
    for doc in docs:
        produced = fn(doc, size=size, overlap=overlap)
        if not produced:
            continue
        for ordinal, piece in enumerate(produced):
            chunk_id = doc.id if len(produced) == 1 else doc.id + "::" + str(ordinal)
            chunks.append(
                Chunk(
                    id=chunk_id,
                    doc_id=doc.id,
                    text=piece.text,
                    title=doc.title,
                    ordinal=ordinal,
                    heading=piece.heading,
                )
            )
        if max_chunks and len(chunks) >= max_chunks:
            return chunks[:max_chunks]
    return chunks
