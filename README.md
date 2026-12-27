# plumb

`plumb` (PyPI distribution `plumb-arch`) is a pure-Python architecture conformance engine for multi-artifact repositories.

It extracts immutable facts from source and config files once per run, derives cross-file relations and graphs, and evaluates architectural rules with unified SARIF-compatible diagnostics.

## Status

`plumb` ships as a standalone pure-Python wheel (`py3-none-any`, PyPI distribution `plumb-arch`) with zero runtime dependencies in its core package.

## Design principles

- Pure Python 3.11+ stdlib core with zero runtime dependencies.
- Pass-dependency DAG scheduling so each file is parsed at most once per run.
- Declarative TOML rules for common checks, with plain Python functions as first-class plugins for domain-specific rules.
- Built-in rule test helpers for fast `tmp_path` pytest regression coverage.

## Development

```bash
just sync
just test
just lint
just build
```
