# Roadmap and honest limitations

This file exists because the README makes claims and every claim needs a place
where its cost is written down. Nothing here is a promise; these are the known
edges of the current release.

## Deliberately not shipped

**Trained dense embeddings.** `dense-lite` is the hashing trick plus a
randomised SVD projection. It is a real dimensionality reduction and it is
measurably worse than BM25 on identifier-heavy text (mean nDCG 0.8063 vs 0.9373
across the sweep). Shipping a trained encoder would mean a model download, a
tokenizer dependency and a re-index per model, which is the exact friction the
tool avoids. The comparison table in the README says this out loud.

**Chunk-level relevance grading.** Evaluation is document-level: a document is
credited at the rank of its best chunk and duplicate chunks collapse. That
inflates recall for long documents relative to a chunk-graded metric. Fixing it
needs a chunk-level gold set format, which changes the dataset contract; it is
the first item in the next section.

**Approximate nearest-neighbour search.** `dense-lite` and `fuzzy` scan all
candidates. At 121 chunks that is 1.5 ms and 9.6 ms per query; at 11,355 chunks
the fuzzy scan would be ~10x that. BM25 and TF-IDF do not have this problem
because they only touch postings for query terms (3.0-3.2 ms/query on the 5 MB
corpus).

**YAML datasets, PDF ingestion, HTML scraping.** Out of scope. The tool reads
JSONL and nothing else, so it has no parser surface to defend.

## Next

1. **Graded chunk-level metrics.** Accept a `grades` map in the query file and
   report graded nDCG over chunks, next to the current document-level recall.
2. **A held-out split.** `--holdout 0.5` tunes `k1`, `b` and fusion weights on a
   dev half and reports on the other half, so the leaderboard cannot be gamed by
   tuning on the test set.
3. **Streaming index build.** Chunking currently holds every chunk in memory
   (~11 MB of index for a 5 MB corpus is fine; 500 MB is not). A two-pass
   builder writes postings to disk and merges.
4. **Optional numpy acceleration.** Same algorithm, vectorised projection behind
   a `[fast]` extra, with a benchmark that shows what it actually buys instead
   of claiming a speedup.
5. **Learned-sparse expansion.** Approximate SPLADE-style term weighting with
   pseudo-relevance feedback, evaluated on the same sweep.

## Measurement caveats

- Latency numbers are single-threaded wall clock on the machine recorded in
  `docs/benchmarks.md`. They are indicative, not a specification.
- The demo corpus is 58 hand-written documents. It is large enough to separate
  the five retrievers on this query set and far too small to generalise from.
  The point of the repository is that you can run the same sweep on your own
  corpus in one command.
- The gold set has one or two relevant documents per query. Recall@10 is close
  to 1.0 for most recipes as a direct consequence; the ranking metrics (MRR,
  nDCG) are the discriminating ones at that size.
