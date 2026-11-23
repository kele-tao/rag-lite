# Security policy

## Supported versions

| Version | Supported |
| --- | --- |
| 1.x | yes |

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately
through GitHub's "Report a vulnerability" button on the repository's Security
tab, or email the maintainer listed in `pyproject.toml`.

Include:

- the affected command or API,
- a minimal reproduction,
- the impact you believe it has.

You can expect an acknowledgement within two business days and a decision on a
fix within ten business days.

## Threat model

rag-lite is an offline analysis tool. It:

- opens only the files and directories you name on the command line,
- performs no network requests,
- executes no code from the datasets it reads,
- writes only the artifacts you ask for (`--out`, `--md`, `--json-out`,
  `--html`) and the index directory from `build-index`.

Relevant hardening that is already in place:

- JSON dataset files are parsed with `json`, never `eval`.
- The HTML report escapes every value it interpolates, so a document title
  containing markup cannot inject script into the generated report.
- The report ships no JavaScript and loads no remote assets, so it cannot
  phone home when opened.
- Index files carry a format version and are rejected when the version does not
  match, instead of being interpreted as if they were current.

Out of scope: denial of service through pathologically large inputs on your own
machine, and anything that requires an attacker to already control the files
you pass to the tool.
