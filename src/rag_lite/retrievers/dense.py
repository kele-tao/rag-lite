"""dense-lite: a dependency-free dense retriever.

Two layers, both pure Python:

1. Hashing trick (a "hashing vectoriser"): every token is hashed into one of D
   buckets with a signed second hash, which is a random projection of the sparse
   one-hot space and costs O(tokens) to compute.
2. SVD-lite: reduce the D-dim hashed rows to d dims with a randomised range
   finder. A seeded Gaussian Omega (D x d) is multiplied once against the corpus
   matrix to get Y = X @ Omega, Y is orthonormalised into Q (columns
   orthonormal), and the feature-space basis B = Q^T @ X (d x D) gives the
   projection matrix P = B^T (D x d). Rows become X @ P, and a new query is
   projected with the same P, so queries and documents live in one space.
   Optional subspace iterations sharpen the dominant directions.

This is the same algorithm family as a truncated SVD, without numpy. It is not a
neural embedding model and the README says so: it captures co-occurrence
structure only, so it wins on paraphrase-ish queries and loses on rare
identifiers.
"""
from __future__ import annotations

import math
import random

from ..index import Index
from .base import Hit, rank

DEFAULT_DIMS = 256
DEFAULT_REDUCE = 64
DEFAULT_SEED = 7


def _signed_hash(token: str) -> tuple[int, float]:
    """Stable 64-bit FNV-1a hash -> (bucket, sign).

    Python's built-in hash() is salted per process, which would break
    determinism across runs; this one is fixed by construction.
    """
    h = 0xCBF29CE484222325
    for byte in token.encode("utf-8"):
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    sign = 1.0 if (h >> 63) & 1 else -1.0
    return h & 0x7FFFFFFFFFFFFFFF, sign


class DenseLiteRetriever:
    name = "dense-lite"

    def __init__(
        self,
        index: Index,
        dims: int = DEFAULT_DIMS,
        reduce: int = DEFAULT_REDUCE,
        seed: int = DEFAULT_SEED,
        n_iter: int = 1,
    ) -> None:
        if dims < 8:
            raise ValueError("dims must be >= 8")
        self.index = index
        self.dims = dims
        self.reduce = max(2, min(reduce, dims))
        self.seed = seed
        self.n_iter = max(0, n_iter)
        self.raw = self._hashed_matrix()
        self.projection = self._fit_projection(self.raw)
        reduced = self._apply(self.raw, self.projection)
        self.vectors = [self._normalise(row) for row in reduced]

    def _hashed_matrix(self) -> list[list[float]]:
        return [self._hashed_row(chunk.index_text) for chunk in self.index.chunks]

    def _hashed_row(self, text: str) -> list[float]:
        row = [0.0] * self.dims
        for term, tf in self.index.analyzer.bag(text).items():
            bucket, sign = _signed_hash(term)
            weight = (1.0 + math.log(tf)) * self.index.idf(term)
            row[bucket % self.dims] += sign * weight
        return row

    def _random_basis(self) -> list[list[float]]:
        """Gaussian Omega (dims x reduce) from a seeded PRNG."""
        rng = random.Random(self.seed * 7919 + self.dims + self.reduce)
        return [[rng.gauss(0.0, 1.0) for _ in range(self.reduce)] for _ in range(self.dims)]

    @staticmethod
    def _matmul(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
        cols = len(right[0])
        out: list[list[float]] = []
        for row in left:
            acc = [0.0] * cols
            for j, value in enumerate(row):
                if value == 0.0:
                    continue
                basis_row = right[j]
                for c in range(cols):
                    acc[c] += value * basis_row[c]
            out.append(acc)
        return out

    @staticmethod
    def _transpose(matrix: list[list[float]]) -> list[list[float]]:
        return [list(column) for column in zip(*matrix, strict=False)]

    def _orthonormal_columns(self, matrix: list[list[float]], width: int) -> list[list[float]]:
        """Modified Gram-Schmidt on the columns; returns matrix with orthonormal columns."""
        columns = self._transpose(matrix)
        basis: list[list[float]] = []
        for index, column in enumerate(columns):
            vector = list(column)
            for previous in basis:
                dot = sum(a * b for a, b in zip(vector, previous, strict=False))
                vector = [a - dot * b for a, b in zip(vector, previous, strict=False)]
            norm = math.sqrt(sum(a * a for a in vector))
            if norm < 1e-12:
                # Degenerate direction: fall back to an axis so the basis stays
                # orthonormal instead of collapsing the projection.
                vector = [0.0] * len(vector)
                vector[index % len(vector)] = 1.0
                for previous in basis:
                    dot = sum(a * b for a, b in zip(vector, previous, strict=False))
                    vector = [a - dot * b for a, b in zip(vector, previous, strict=False)]
                norm = math.sqrt(sum(a * a for a in vector)) or 1.0
            basis.append([a / norm for a in vector])
        del width
        return self._transpose(basis)

    def _fit_projection(self, matrix: list[list[float]]) -> list[list[float]]:
        """Randomised range finder; returns P (dims x reduce)."""
        y = self._matmul(matrix, self._random_basis())
        q = self._orthonormal_columns(y, self.reduce)
        projection = self._transpose(self._matmul(self._transpose(q), matrix))
        for _ in range(self.n_iter):
            reduced = self._matmul(matrix, projection)
            refined = self._transpose(self._matmul(self._transpose(reduced), matrix))
            projection = self._orthonormal_columns(refined, self.reduce)
        return projection

    @staticmethod
    def _apply(matrix: list[list[float]], projection: list[list[float]]) -> list[list[float]]:
        return DenseLiteRetriever._matmul(matrix, projection)

    @staticmethod
    def _normalise(vector: list[float]) -> list[float]:
        norm = math.sqrt(sum(value * value for value in vector))
        if norm < 1e-12:
            return vector
        return [value / norm for value in vector]

    def embed(self, text: str) -> list[float]:
        """Project a query with the same basis that fitted the corpus."""
        return self._normalise(self._apply([self._hashed_row(text)], self.projection)[0])

    def search(self, query: str, k: int) -> list[Hit]:
        vector = self.embed(query)
        hits = []
        for position, doc_vector in enumerate(self.vectors):
            score = sum(a * b for a, b in zip(vector, doc_vector, strict=False))
            if score <= 0.0:
                continue
            meta = self.index.chunks[position]
            hits.append(
                Hit(
                    chunk_id=meta.id,
                    doc_id=meta.doc_id,
                    score=score,
                    chunk_index=position,
                    text=meta.text,
                    title=meta.title,
                    heading=meta.heading,
                )
            )
        return rank(hits, k)
