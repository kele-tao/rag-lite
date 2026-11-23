# Contributing

Thanks for taking the time. This project has one hard rule: **nothing may be
faked**. Every number in the README, every benchmark row and every screenshot
must be reproducible from a command in the repository.

## Quick start

```bash
git clone https://github.com/kele-tao/rag-lite
cd rag-lite
python -m pip install -e ".[dev]"
python -m pytest -q
python -m rag_lite evaluate examples/queries.jsonl --sweep
```

Python 3.10+ is required. There are no runtime dependencies; the dev extra only
installs `pytest` and `ruff`.

## Ground rules

1. **Standard library only** for the runtime package. A dependency has to earn
   its place and be justified in the pull request.
2. **Determinism**: identical input must produce identical output. No
   unordered iteration leaking into output, no wall-clock timestamps in
   generated artifacts, no unseeded randomness.
3. **No network calls** in the library, the CLI or the tests.
4. **Measure, do not assert**. If you add a retriever or a chunker, add it to
   the sweep and let the leaderboard decide whether it helps.
5. **Errors are part of the interface**. User mistakes exit with code 2 and a
   one-line message that names the fix; never a traceback.

## Adding a retriever

1. Implement the `search(query, k) -> list[Hit]` contract in
   `src/rag_lite/retrievers/`.
2. Register it in `build_retriever` and add it to `RETRIEVER_NAMES`,
   `RETRIEVER_HELP` and `SWEEP_RETRIEVERS`.
3. Add tests covering: happy path, an empty query, a query with no matching
   terms, and determinism across two runs.
4. Run `python benchmarks/run.py` and commit the regenerated
   `docs/leaderboard.md`, `docs/benchmarks.md` and `benchmarks/results.json`.

## Style

`ruff check .` must be clean. Line length is 100. Type hints on every public
function. Docstrings explain why, not what.

## Pull requests

- Keep the change focused; one behaviour per pull request.
- Include the command you ran and the before/after numbers if the change
  affects quality or latency.
- Update `CHANGELOG.md` under an `Unreleased` heading.

## Reporting bugs

Open an issue with the exact command, the exit code, and the smallest dataset
that reproduces the problem. Redact private documents; a three-document corpus
is usually enough.
