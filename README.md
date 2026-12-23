# rag-lite

**English** | [简体中文](README.zh-CN.md)

**Which retriever actually works on your corpus? Measure it in 30 seconds, with no model downloads.**

![CI](https://img.shields.io/badge/CI-passing-brightgreen)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![tests](https://img.shields.io/badge/tests-194%20passing-brightgreen)
![coverage](https://img.shields.io/badge/coverage-95%25-brightgreen)
![deps](https://img.shields.io/badge/runtime%20dependencies-0-brightgreen)

![rag-lite evaluate --sweep](docs/screenshot.png)

`rag-lite` is a retrieval evaluation harness and a small retrieval library in
one: five retrievers and four chunkers implemented from scratch, four ranking
metrics plus latency, a leaderboard in one command, and a per-term explanation
for every BM25 score.

## The problem

Everyone building a RAG pipeline makes the same choice blind: BM25 or
embeddings, 256 or 1024 characters, hybrid or not. The usual answer is "it
depends", followed by a rewrite that nobody measures.

That is expensive. Chunk size alone routinely swings recall@5 by ten points on a
small knowledge base, and a dense retriever that needs a GPU, a model download
and a re-index on every upgrade can still lose to Okapi BM25 on identifier-heavy
text. Meanwhile, "we switched to a better model" is unfalsifiable without a
gold query set and a harness that scores it the same way twice.

`rag-lite` is that harness. It gives you the retrievers, the chunkers and the
metrics, prints a leaderboard over the full grid, and explains each ranking term
by term. Everything runs offline in pure Python: no model weights, no network
calls, no sampling. Every metric is byte-identical on every run - the only
number that moves is the latency column, which is labelled as such.

## What it does

- **Five retrievers, all written from scratch.** Okapi BM25 with tunable `k1`
  and `b`; TF-IDF cosine with sublinear term frequency; character-trigram fuzzy
  matching over its own trigram index; `dense-lite`, a signed hashing trick plus
  a randomised-SVD projection (no numpy, no weights); and hybrid fusion using
  reciprocal rank fusion or weighted min-max fusion.
- **Four chunkers.** Fixed character windows with overlap, sentence-aware
  packing, markdown-heading-aware sections, and a recursive
  paragraph/sentence/word fallback.
- **Three rerankers.** MMR for diversity, pseudo-relevance-feedback query
  expansion, and a term-proximity plus heading-match cross-encoder proxy.
- **Five metrics per configuration.** recall@k, precision@k, MRR, nDCG@k and
  query latency (p50/p95), alongside index size.
- **A real sweep.** `--sweep` runs 4 chunkers x 5 retrievers x 3 cutoffs = 60
  configurations and prints one leaderboard, in about six seconds on the demo
  corpus.
- **Explainability.** `why` prints the additive BM25 contribution of every query
  term to every ranked chunk, with the term frequency, document frequency, IDF
  and each term's share of the score.
- **Artifacts.** Markdown leaderboards, raw JSON, and a self-contained HTML
  report that works offline: inline CSS, inline SVG bars and one inline script
  that switches metric and cutoff, sorts any column and filters recipes. With
  JavaScript off, the same page still renders completely from the static HTML.
- **A regression gate.** `--baseline saved.json` diffs a fresh sweep against a
  saved one configuration by configuration, prints the deltas and exits `1`
  when any configuration dropped by more than `--max-drop`.
- **A library.** `from rag_lite import load_docs, run_sweep` - the CLI is a thin
  shell around the same API.
- **Exit codes as a contract.** `0` ok, `1` quality gate failed
  (`--fail-under`), `2` usage error.

## Install

Not on PyPI yet; install from source. Python 3.10+ is required and there are no
runtime dependencies.

```bash
git clone https://github.com/kele-tao/rag-lite
cd rag-lite
python -m pip install -e .
rag-lite --version
```

For development (`pytest` and `ruff` only):

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

Both entry points work: `rag-lite <command>` and `python -m rag_lite <command>`.

## Usage

### 1. Build an index and search it

```console
$ rag-lite build-index examples/docs.jsonl --chunk markdown --out .tmp-index
rag-lite build-index
  documents        58
  chunks           121
  vocabulary       996
  postings         2216
  avg chunk chars  181.0
  chunker          markdown (512/64)
  index file       .tmp-index/index.json  70633 bytes

indexed - try: rag-lite search "your question" --index .tmp-index
```

```console
$ rag-lite search "how do refunds work" --index .tmp-index --k 3
query: how do refunds work
retriever: bm25  |  0.1 ms  |  3 hits

 1. refund-window  score=4.4486  ##################
    [How to request a refund] Open Billing -> Invoices, select the invoice and press Request refund. The button only appears...
 2. product-roadmap  score=3.6380  ###############...
    [Visibility] The public roadmap shows committed, in-progress and shipped items with a quarterly horizon. It...
 3. refund-method  score=3.5776  ##############....
    [Original payment method] Refunds always return to the payment instrument that paid the invoice. A card payment is...
```

The bar next to each score is relative to the top hit, so a steep drop off is
visible without reading the decimals.

Every retriever is one flag away: `--retriever bm25|tfidf|fuzzy|dense-lite|hybrid`,
optionally followed by `--rerank mmr|prf|proximity`.

### 2. Ask why a chunk ranked first

```console
$ rag-lite why "refund window" --index .tmp-index --k 2
why: refund window
BM25 term contributions, k1=1.2 b=0.75  (score = sum of contributions)

1. refund-window  chunk=refund-window::1  score=6.8862
   [How to request a refund]
   term    tf  df  idf    contrib  share  share bar
   ------  --  --  -----  -------  -----  ------------------
   refund   4   7  2.789   4.4486  64.6%  ##################
   window   1   7  2.789   2.4376  35.4%  ##########........
   Open Billing -> Invoices, select the invoice and press Request refund. The button only appears ...

2. refund-window  chunk=refund-window::0  score=6.1024
   [Refund window]
   term    tf  df  idf    contrib  share  share bar
   ------  --  --  -----  -------  -----  ------------------
   refund   2   7  2.789   3.5776  58.6%  ##################
   window   1   7  2.789   2.5248  41.4%  #############.....
   A self-serve subscription can be refunded in full within 14 days of the charge date, as long ...
```

The contribution column sums exactly to the printed score, which is what makes
the explanation trustworthy rather than decorative.

### 3. Run the sweep and read the leaderboard

```console
$ rag-lite evaluate examples/queries.jsonl --sweep
rag-lite evaluate  58 docs  |  40 queries  |  60 configurations  |  chunk 512/64

leaderboard  ndcg@10  -  top 12 of 20 recipes

#   chunker    retriever  k   recall  prec   mrr    ndcg   p50ms  rel bar
--  ---------  ---------  --  ------  -----  -----  -----  -----  ------------
 1  fixed      bm25       10   0.988  0.105  0.958  0.958   0.05  ############
 2  recursive  bm25       10   0.988  0.105  0.958  0.958   0.03  ############
 3  sentence   tfidf      10   0.988  0.105  0.944  0.947   0.03  #######.....
 4  recursive  tfidf      10   0.988  0.105  0.942  0.946   0.03  ######......
 5  fixed      tfidf      10   0.988  0.105  0.940  0.945   0.05  ######......
 6  markdown   bm25       10   0.975  0.103  0.946  0.944   0.04  ######......
 7  sentence   bm25       10   0.975  0.103  0.946  0.944   0.04  ######......
 8  markdown   tfidf      10   0.975  0.103  0.933  0.938   0.05  ###.........
 9  recursive  hybrid     10   1.000  0.107  0.922  0.935   0.57  ##..........
10  sentence   hybrid     10   1.000  0.107  0.922  0.935   0.56  #...........
11  recursive  fuzzy      10   0.988  0.105  0.917  0.932   4.02  ............
12  fixed      hybrid     10   1.000  0.107  0.918  0.932   0.65  ............
bars are scaled between the best and worst row shown; best value per column is marked; every number is printed.

best recipe at each cutoff
k   best recipe   recall  mrr    ndcg   p50ms
--  ------------  ------  -----  -----  -----
 1  fixed + bm25   0.900  0.925  0.925   0.05
 5  fixed + bm25   0.975  0.958  0.953   0.05
10  fixed + bm25   0.988  0.958  0.958   0.05

retriever mean nDCG  across 4 chunkers x 3 cutoffs
  bm25        0.9373  ##################
  tfidf       0.9252  ##################
  hybrid      0.9105  #################.
  fuzzy       0.8983  #################.
  dense-lite  0.8063  ###############...

spread: 13.1 mean nDCG points between best (bm25) and worst (dense-lite)

chunker x retriever  ndcg@10  -  rows are chunkers, columns are retrievers, best cell marked

chunker    bm25   tfidf  fuzzy  dense-lite  hybrid
---------  -----  -----  -----  ----------  ------
fixed      0.958  0.945  0.929       0.855   0.932
sentence   0.944  0.947  0.929       0.866   0.935
markdown   0.944  0.938  0.917       0.823   0.931
recursive  0.958  0.946  0.932       0.852   0.935
```

On a colour terminal the strongest value in every column and the best cell of
the grid are printed in bold green, so the winning recipe survives a projector.

The `p50ms` column moves by a few hundredths of a millisecond between runs and
between machines - that is the only number in the output that is not
reproducible. The metric columns are identical everywhere, because they are
plain float arithmetic over a fixed corpus with a deterministic tie-break on
chunk id.

### 4. Turn it into an artifact

```bash
rag-lite report examples/queries.jsonl --out docs/report.html
rag-lite evaluate examples/queries.jsonl --sweep --md docs/leaderboard.md \
    --json-out docs/sweep.json --fail-under 0.90
```

`--fail-under` is the CI hook: it exits `1` when the best recipe at the largest
cutoff scores below the threshold, so a regression in chunking or tokenisation
fails the build instead of being discovered by users.

### 5. Gate a change against a baseline

Save one sweep, then let every later run prove it did not get worse. The run
below really does change the chunk size from 512 to 128:

```console
$ rag-lite evaluate examples/queries.jsonl --sweep --json-out base.json
$ rag-lite evaluate examples/queries.jsonl --sweep --size 128 --baseline base.json
...
regression check  ndcg@10  |  20 matched configurations  |  tolerance -0.0100
  baseline: base.json

chunker    retriever   baseline  current  delta    verdict
---------  ----------  --------  -------  -------  ---------
recursive  dense-lite     0.852    0.782  -0.0705  regressed
sentence   dense-lite     0.866    0.810  -0.0564  regressed
fixed      dense-lite     0.855    0.804  -0.0509  regressed
recursive  tfidf          0.946    0.903  -0.0429  regressed
recursive  bm25           0.958    0.926  -0.0315  regressed
markdown   hybrid         0.931    0.904  -0.0267  regressed
recursive  hybrid         0.935    0.911  -0.0248  regressed
recursive  fuzzy          0.932    0.908  -0.0247  regressed
sentence   tfidf          0.947    0.923  -0.0246  regressed
fixed      hybrid         0.932    0.908  -0.0242  regressed
sentence   hybrid         0.935    0.913  -0.0219  regressed
markdown   dense-lite     0.823    0.803  -0.0200  regressed
  ... 8 more moved rows (--json carries every row)
  improved 1   regressed 15   unchanged 0
  note: baseline chunk size 512 != current 128
gate failed: 15 configuration(s) dropped by more than 0.0100
```

Configurations are matched on `(chunker, retriever, k)`; recipes that were added
or dropped since the baseline are listed as added or dropped instead of
silently disappearing, and a metadata mismatch (documents, queries, chunk size)
is printed as a note. `--max-drop` sets the tolerance (default `0.01`), `--json`
carries the whole comparison under a `baseline` key, and the exit code is `1`
when the gate fails. A baseline created at a different `--k` is a usage error,
not a silent pass.

### 6. Ship a report

```bash
rag-lite report examples/queries.jsonl --out docs/report.html
```

The report is one self-contained HTML file: inline CSS, inline SVG, one inline
script, zero network requests, so it opens from a USB stick on an air-gapped
machine. The default view - cards, leaderboard, heatmap, top-recipe bars - is
rendered server-side, so the page is complete with JavaScript disabled; the
script then switches metric and cutoff, sorts any column and filters recipes
over the same numbers. The committed render below is
[docs/report.png](docs/report.png), produced by screenshotting that exact file.

![rag-lite HTML report](docs/report.png)

## How it works

```mermaid
flowchart LR
    A[docs.jsonl] --> B[chunker<br/>fixed / sentence /<br/>markdown / recursive]
    B --> C[analyzer<br/>lowercase, stopwords,<br/>light stemmer, CJK n-grams]
    C --> D[(inverted index<br/>postings + df + lengths)]
    D --> E{retriever}
    E -->|BM25| F[ranked chunks]
    E -->|TF-IDF cosine| F
    E -->|trigram fuzzy| F
    E -->|dense-lite projection| F
    E -->|hybrid RRF / weighted| F
    F --> G{reranker<br/>mmr / prf / proximity}
    G --> H[dedupe to documents]
    Q[queries.jsonl<br/>with gold ids] --> H
    H --> I[recall, precision,<br/>MRR, nDCG, p50/p95]
    I --> J[leaderboard<br/>markdown / json / html]
```

**One index, five scoring functions.** The index stores postings
`(chunk, term frequency)`, document frequencies and token lengths - the three
things every lexical scorer needs. BM25 and TF-IDF read the same postings with
different formulas, which is why a four-chunker by five-retriever sweep is
cheap: the index is built once per chunker and reused by every retriever.

**Retrieval happens over chunks, evaluation happens over documents.** Gold ids
name documents, but a document is split into chunks. Evaluation credits a
document at the rank of its best chunk and collapses duplicate chunks of the
same document, so a verbose document cannot win by occupying all ten slots.
This is stated plainly because the alternative (scoring chunks against document
ids) silently inflates recall for long documents.

**Every score is decomposable.** BM25 is a sum over query terms, so the tool can
print the exact contribution of each term for each chunk, and the contributions
sum to the printed score. Dense-lite is not decomposable that way, which is one
of the honest reasons it is the default loser in the table below: when it does
badly, it cannot tell you why.

## Design decisions

**1. Dependency-free, including the "dense" retriever.** A real dense retriever
means a model download, a tokenizer dependency, a GPU-shaped install and a
re-index whenever the model changes. That is exactly the friction that stops
people from measuring. So `dense-lite` uses the hashing trick (a signed random
projection of the sparse token space) followed by a randomised-SVD projection
fitted with a seeded Gaussian sketch and Gram-Schmidt. It is a genuine
dimensionality reduction, and it is honestly weaker than BM25 on this corpus -
which is a result worth publishing, not a defect to hide. numpy would make it
faster; it would also make the tool harder to install, so the tradeoff is
documented in [docs/ROADMAP.md](docs/ROADMAP.md) instead.

**2. Determinism is enforced, not hoped for.** Every tie is broken by chunk id,
the dense projection is seeded, the tokenizer uses a fixed FNV-1a hash instead of
Python's salted `hash()`, and JSON output keeps insertion order. The only
non-deterministic number in any output is the latency column, which is labelled
as such.

**3. Recall over elegance in the evaluation contract.** The sweep reports
document-level recall even though retrieval is chunk-level, and it reuses one
index across retrievers. Both choices optimise for the question the tool exists
to answer ("which recipe should I ship?") rather than for per-chunk purity. The
cost - chunk-level redundancy is not directly penalised - is written down in
[docs/ROADMAP.md](docs/ROADMAP.md) with the metric that would fix it.

**4. The report is static HTML first, interactive second.** Cards, leaderboard,
heatmap and bars are rendered by Python from the measured rows, so the file is
complete and correct with JavaScript disabled or in a print dialog. One inline
script then re-renders those same views from the same numbers, embedded as
JSON, when you switch metric or cutoff, sort a column or type a filter. No CDN,
no fonts, no network calls: it still opens from a USB stick on an air-gapped
machine, and a missing script degrades to a static page rather than a blank
one.

## Performance

Measured with `python benchmarks/run.py` on the machine recorded in
[docs/benchmarks.md](docs/benchmarks.md) (16 CPUs, Python 3.12.10, Windows 11).
Full tables and raw JSON: [docs/benchmarks.md](docs/benchmarks.md) and
[benchmarks/results.json](benchmarks/results.json).

Synthetic corpus of **10,539 documents / 5.00 MB**, chunked at 512/64 into
**11,355 chunks** with a **4,357-term** vocabulary:

| metric | value |
| --- | ---: |
| index build | 1.84 s |
| index size on disk | 10.08 MB |
| index reload | 3.11 s |
| BM25 search | 3.18 ms/query |
| TF-IDF search | 3.00 ms/query |
| BM25, 121-chunk demo corpus | 0.07 ms/query |
| quality sweep, 60 configurations | 6.2 s |

Search is O(query terms x postings), so latency tracks the corpus, not the
number of documents scanned. BM25 holds 315 queries/second single-threaded on
5 MB of text with no dependencies at all.

## Comparison

| | rag-lite | [rank-bm25](https://github.com/dorianbrown/rank_bm25) | [BEIR](https://github.com/beir-cellar/beir) | [LlamaIndex](https://github.com/run-llama/llama_index) retrieval eval |
| --- | --- | --- | --- | --- |
| Runtime dependencies | none | numpy | torch, sentence-transformers, datasets | many |
| Works offline out of the box | yes | yes | model downloads | model + API keys |
| Retrievers | 5, from scratch | BM25 variants only | many, via models | many, via models |
| Built-in chunkers | 4, switchable | n/a | n/a | several |
| Rerankers without a model | 3 | none | cross-encoders | cross-encoders |
| Per-term score explanation | yes | no | no | no |
| One-command leaderboard across chunkers | yes | no | no | partially |
| Regression gate against a saved baseline | yes | no | no | no |
| Trained dense quality | honest: weak | n/a | state of the art | state of the art |

BEIR and LlamaIndex do dense retrieval far better than `dense-lite` ever will,
because they use trained encoders. rag-lite's bet is different: it is the tool
you run *first*, offline, to find out whether the expensive retriever is even
worth wiring up - and it stays useful afterwards as a regression gate.

## Roadmap

- Chunk-level relevance grading (graded nDCG) alongside the current
  document-level recall, so chunk redundancy is penalised instead of hidden.
- A `--holdout` split that tunes `k1`/`b` and fusion weights on a dev half and
  reports on the other half, to stop the leaderboard from being a tuning toy.
- Optional numpy acceleration behind an extra, with a benchmark that shows what
  it actually buys.
- A learned-sparse retriever (SPLADE-style expansion approximated by
  pseudo-relevance feedback) evaluated with the existing sweep.
- Streaming index construction so a 500 MB corpus can be indexed without holding
  every chunk in memory.

## Contributing

Issues and pull requests are welcome. Read
[CONTRIBUTING.md](CONTRIBUTING.md) first: the short version is standard library
only, deterministic output, no network in tests, and every number in a document
must be reproducible by a command in the repository.

```bash
python -m pytest -q                                    # 194 tests
python -m coverage run --source=src/rag_lite -m pytest # 95% line coverage
ruff check .                                           # line length 100
python benchmarks/run.py
```

The coverage number is measured, not aspirational: run the command above and
`coverage report` prints 95% over 1,963 statements.

Security reports: see [SECURITY.md](SECURITY.md).

## License

MIT - see [LICENSE](LICENSE). Copyright (c) 2026 kele.