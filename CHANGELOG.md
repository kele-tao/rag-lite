# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-23

### Added

- `evaluate --baseline <sweep.json>`: a regression gate. Configurations are
  matched by `(chunker, retriever, k)`, deltas are printed worst drop first,
  added/removed recipes and metadata mismatches are listed, and the command
  exits `1` when any configuration dropped by more than `--max-drop`
  (default `0.01`). `--json` carries the comparison under a `baseline` key.
- The HTML report is now interactive: metric and cutoff tabs, sortable
  columns, chunker and retriever filters, a recipe search box and a
  `chunker x retriever` heatmap, driven by one inline script over the same
  numbers embedded as JSON. The server-rendered view stays as the
  no-JavaScript fallback, and there are still no remote assets.
- `evaluate --sweep` prints the `chunker x retriever` matrix with the best
  cell marked; best value per column is highlighted in the leaderboard; each
  `search` hit prints a score bar relative to the top hit.
- Runnable examples in every `--help`, and a reorganised bare `rag-lite`
  overview with a quick start.

### Changed

- Test suite grew from 161 to 194 tests (the baseline gate and the report
  payload have their own tests); line coverage stays at 95%.

## [1.0.0] - 2026-11-23

### Added

- Retrievers, all implemented from scratch without numpy or a model download:
  Okapi BM25 (tunable `k1`/`b`), TF-IDF cosine with sublinear tf, character
  trigram fuzzy matching over a trigram inverted index, `dense-lite` (signed
  hashing trick plus a randomised-SVD projection), and hybrid fusion with
  reciprocal rank fusion or weighted min-max fusion.
- Four chunkers: fixed windows with overlap, sentence-aware packing,
  markdown-heading-aware sections and a recursive paragraph/sentence/word
  fallback.
- Three LLM-free rerankers: MMR for diversity, pseudo-relevance feedback query
  expansion, and a term-proximity plus heading-match cross-encoder proxy.
- Evaluation with recall@k, precision@k, MRR and nDCG@k, per-cutoff
  leaderboards, p50/p95 latency, index size, and a full chunker x retriever
  sweep in one command.
- `why` explains a BM25 ranking term by term with the exact additive
  contributions.
- Self-contained HTML reports with inline SVG bars, no CDN and no JavaScript.
- Deterministic JSON output for every command that has a table.
- Exit codes: 0 success, 1 quality gate failed, 2 usage error.

### Known limitations

- `dense-lite` is a hashing plus random-projection model, not a trained
  embedding. It loses to BM25 on rare identifiers, as the benchmark shows.
- The fuzzy retriever scans candidate chunks from a trigram index; it is
  accurate but the slowest retriever by an order of magnitude.
- Evaluation is document-level: a document is credited at the rank of its best
  chunk, so chunk-level redundancy is not penalised directly.
