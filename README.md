# plumb

`plumb` (PyPI distribution `plumb-arch`) is a pure-Python architecture conformance engine for Python 3.11 and later. It scans a repository once per run, caches per-file facts and relation graphs, and evaluates declarative TOML rules or Python plugin rules into text, JSON, or SARIF 2.1.0 diagnostics.

## Core package

The core package requires Python 3.11 or later and ships as a zero-dependency `py3-none-any` wheel. Optional extras add YAML (`plumb-arch[yaml]`) and tree-sitter C++ (`plumb-arch[treesitter]`) parsers with stdlib fallbacks.

Read [Plumb v0.3 architecture](docs/v0.3_architecture.md) for the four-layer Shearing Stack, intra-core module DAG, governance codes, and the v0.2 to v0.3 migration table.

## CLI commands

Run `plumb --help` to view all flags. The CLI provides five subcommands.

| Command | Purpose |
| --- | --- |
| `plumb check` | Evaluate rules from `plumb.toml` across the repository or changed files (`--files`) with `text`, `json`, or `sarif` output. |
| `plumb freeze` | Write current non-governance violations to a `schema_version = 2` baseline file. |
| `plumb graph` | Export a relation graph (`python`, `cpp`, `pyproject`, or a plugin source) as Mermaid or DOT with optional `--collapse N`. |
| `plumb list-rules` | Print all registered rules with their codes, IDs, scopes, and severities. |
| `plumb scan` | Report scanned counts, list included paths (`--show-files`), or trace ignore rules (`--explain PATH`). |

## Pre-commit hooks

This repository defines two hooks in [.pre-commit-hooks.yaml](.pre-commit-hooks.yaml).

| Hook ID | Behavior |
| --- | --- |
| `plumb-check` | Runs `plumb check --files` on changed files and evaluates only file-scoped rules. |
| `plumb-check-repo` | Runs `plumb check` across the full repository and evaluates all rules. |

## Development

Use the recipes in [justfile](justfile) to sync the environment, run all checks, and build distributions:

```bash
just sync
just check
just build
```

Run individual checks with `just format-check`, `just lint`, `just arch-check`, and `just test`.
