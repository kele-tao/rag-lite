"""Shared retriever interface and result type."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Hit:
    """One ranked chunk. doc_id is what evaluation scores against."""

    chunk_id: str
    doc_id: str
    score: float
    chunk_index: int
    text: str
    title: str
    heading: str = ""
    detail: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def location(self) -> str:
        return self.heading or self.title

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "score": round(self.score, 6),
            "title": self.title,
            "heading": self.heading,
            "text": self.text,
        }
        if self.detail:
            out["detail"] = self.detail
        return out


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[Hit]:
        """Return at most k hits, best first, deterministic ties."""
        ...


def rank(hits: list[Hit], k: int) -> list[Hit]:
    """Stable sort by descending score, then chunk id, then truncate."""
    hits.sort(key=lambda h: (-h.score, h.chunk_id))
    return hits[:k]
