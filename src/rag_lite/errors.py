"""Exceptions that the CLI turns into friendly one-line errors."""
from __future__ import annotations


class RagLiteError(Exception):
    """Base class for all expected, user-facing errors (exit code 2)."""


class DatasetError(RagLiteError):
    """Malformed or missing corpus/query data."""


class ConfigError(RagLiteError):
    """Invalid combination of command line options or unknown index."""


class IndexError(RagLiteError):
    """The on-disk index is missing, stale or corrupt."""
