# Generated artifacts

Everything in this directory is produced by running the tool. Nothing is
hand-written, and each file names the command that regenerates it.

| file | produced by | what it shows |
| --- | --- | --- |
| `screenshot.png` | `python ../.tools/term_screenshot.py --cmd "python -m rag_lite evaluate examples/queries.jsonl --sweep" --out docs/screenshot.png --title "rag-lite evaluate --sweep" --cwd .` | the real terminal output of the sweep |
| `leaderboard.md` | `python benchmarks/run.py` | all 60 configurations ranked by nDCG@5 |
| `benchmarks.md` | `python benchmarks/run.py` | corpus size, index size, build/save/reload time, latency |
| `sweep.json` | `rag-lite evaluate examples/queries.jsonl --sweep --json-out docs/sweep.json` | the raw numbers behind the leaderboard, and the baseline the `--baseline` example compares against |
| `report.html` | `rag-lite report examples/queries.jsonl --out docs/report.html` | the offline HTML report: static HTML with inline SVG, heatmap and one inline script for the interactive views |
| `report.png` | `python ../.tools/screenshot.py --html docs/report.html --out docs/report.png --full-page` | a pixel render of that report, embedded in the README |
| `why.txt` | `rag-lite why "refund window" --index .tmp-index --k 2` | per-term BM25 contributions for the top chunks |
| `search.txt` | `rag-lite search "how do refunds work" --index .tmp-index --k 3` | a plain search result listing |

The index used by the two text samples is built with:

```bash
rag-lite build-index examples/docs.jsonl --chunk markdown --out .tmp-index
```

It is not committed: `index.json` is a build artifact and the repository's
`.gitignore` excludes it.
