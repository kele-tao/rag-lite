# rag-lite benchmarks

Reproduce with: python benchmarks/run.py

Machine: 16 CPU(s), Python 3.12.10, Windows-11

## Synthetic corpus (5.00 MB)

| documents | chunks | vocabulary | index size | build | save | reload |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10539 | 11355 | 4357 | 10.08 MB | 1.84 s | 0.95 s | 3.11 s |

## Search latency at k=10

| retriever | corpus | init | ms/query | queries/s |
| --- | --- | ---: | ---: | ---: |
| bm25 | 5.00 MB, 11355 chunks | 0.1 ms | 3.179 | 314.5 |
| tfidf | 5.00 MB, 11355 chunks | 604.4 ms | 2.997 | 333.7 |
| bm25 | demo, 121 chunks | 0.0 ms | 0.074 | 13600.8 |
| tfidf | demo, 121 chunks | 1.7 ms | 0.08 | 12573.5 |
| fuzzy | demo, 121 chunks | 18.2 ms | 9.56 | 104.6 |
| dense-lite | demo, 121 chunks | 648.3 ms | 1.5 | 666.6 |
| hybrid | demo, 121 chunks | 725.7 ms | 2.079 | 481.0 |

dense-lite is measured on the demo corpus only: fitting its projection costs
O(chunks x dims x reduce), which is comfortable for thousands of chunks and
deliberately not claimed for the 5 MB corpus.

## Quality sweep (examples/)

| documents | queries | configurations | wall clock |
| ---: | ---: | ---: | ---: |
| 58 | 40 | 60 | 6.2 s |

Full leaderboard: docs/leaderboard.md
