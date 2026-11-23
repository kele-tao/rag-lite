"""Four chunking strategies, each a pure function Doc -> list[Piece].

Chunking changes recall more than most people expect, which is why it is a
first-class axis in the evaluation sweep instead of a hidden default.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .corpus import Doc
from .errors import ConfigError

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
CLOSERS = ".,;:!?)]}\u3002\uff0c\uff1b\uff1a\uff01\uff1f"


@dataclass(frozen=True)
class Piece:
    text: str
    heading: str = ""


def get_chunker(name: str):
    try:
        return CHUNKERS[name]
    except KeyError:
        raise ConfigError(
            "unknown chunker " + repr(name) + " (choose from " + ", ".join(sorted(CHUNKERS)) + ")"
        ) from None


def _windows(text: str, size: int, overlap: int) -> list[str]:
    """Character windows that prefer to break on whitespace near the cut."""
    text = text.strip()
    if not text:
        return []
    if size <= 0 or len(text) <= size:
        return [text]
    max(1, size - overlap)
    out: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind(" "), window.rfind("\n"))
            if cut > size // 2:
                end = start + cut
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return out


def fixed_chunks(doc: Doc, size: int = 512, overlap: int = 64) -> list[Piece]:
    """Fixed character windows with overlap - the fast, predictable baseline."""
    return [Piece(text=t) for t in _windows(doc.text, size, overlap)]


def sentence_chunks(doc: Doc, size: int = 512, overlap: int = 64) -> list[Piece]:
    """Sentence-aware packing: never split mid-sentence unless a sentence is huge."""
    sentences = [s.strip() for s in SENTENCE_RE.split(doc.text.replace("\n", " ")) if s.strip()]
    pieces: list[Piece] = []
    buf = ""
    for sentence in sentences:
        if len(sentence) > size:
            if buf:
                pieces.append(Piece(text=buf))
                buf = ""
            pieces.extend(Piece(text=t) for t in _windows(sentence, size, overlap))
            continue
        if len(buf) + len(sentence) + 1 > size and buf:
            pieces.append(Piece(text=buf))
            buf = ""
        buf = (buf + " " + sentence).strip() if buf else sentence
    if buf:
        pieces.append(Piece(text=buf))
    return pieces


def markdown_chunks(doc: Doc, size: int = 512, overlap: int = 64) -> list[Piece]:
    """Heading-aware packing: each chunk carries its section heading."""
    heading = ""
    blocks: list[Piece] = []
    current: list[str] = []
    for line in doc.text.splitlines():
        match = HEADING_RE.match(line)
        if match:
            if current:
                blocks.append(Piece(text="\n".join(current).strip(), heading=heading))
                current = []
            heading = match.group(2)
            continue
        current.append(line)
    if current:
        blocks.append(Piece(text="\n".join(current).strip(), heading=heading))
    pieces: list[Piece] = []
    for block in blocks:
        if not block.text:
            continue
        if len(block.text) <= size:
            pieces.append(Piece(text=block.text, heading=block.heading))
            continue
        for part in _windows(block.text, size, overlap):
            pieces.append(Piece(text=part, heading=block.heading))
    return pieces


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _recursive(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text] if text.strip() else []
    for parts in (
        list(_split_paragraphs(text)),
        [s.strip() for s in SENTENCE_RE.split(text.replace("\n", " ")) if s.strip()],
        [w for w in text.split() if w],
    ):
        if len(parts) <= 1:
            continue
        out: list[str] = []
        buf = ""
        for part in parts:
            candidate = (buf + "\n\n" + part).strip() if buf else part
            if len(candidate) > size and buf:
                out.append(buf)
                buf = part
            else:
                buf = candidate
        if buf:
            out.append(buf)
        if all(len(p) <= size for p in out) and out:
            return out
    return _windows(text, size, overlap)


def recursive_chunks(doc: Doc, size: int = 512, overlap: int = 64) -> list[Piece]:
    """Paragraph -> sentence -> word fallback packing."""
    return [Piece(text=t) for t in _recursive(doc.text.strip(), size, overlap) if t]


CHUNKERS = {
    "fixed": fixed_chunks,
    "sentence": sentence_chunks,
    "markdown": markdown_chunks,
    "recursive": recursive_chunks,
}

CHUNKER_HELP = {
    "fixed": "character windows with overlap",
    "sentence": "sentence-aware packing",
    "markdown": "heading-aware markdown sections",
    "recursive": "paragraph -> sentence -> word fallback",
}
