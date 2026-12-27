# plumb

Standalone pure-Python architecture conformance engine.

## Commands

Run these recipes from [justfile](justfile):

- `just sync` installs development dependencies with `uv sync`.
- `just check` runs `just format-check`, `just lint`, `just arch-check`, and `just test`.
- `just build` builds the pure-Python wheel and sdist into `dist/`.

## Core rules and non-goals

Follow these constraints for all changes in this repository:

- Keep core runtime dependencies empty in [pyproject.toml](pyproject.toml). The package must stay pure Python 3.11+ stdlib (`py3-none-any`), with optional extras imported lazily only inside `plumb.facts`.
- Keep the engine domain-agnostic. Put repository-specific or framework-specific rules in consumer plugins loaded through `[plumb].plugins`.
- Non-goals include interprocedural dataflow analysis and a custom query DSL. Express standard checks in `plumb.toml` and custom checks as Python functions.
- Read [Plumb v0.3 architecture](docs/v0.3_architecture.md) for layer boundaries and module structure.

## Enforced gates

| Invariant | Enforcer |
| --- | --- |
| Zero-dependency stdlib core (`PLUMB001`), acyclic imports with `TYPE_CHECKING` (`PLUMB002`), four-layer Shearing Stack (`PLUMB003`), and version parity (`PLUMB004`) | `just arch-check` ([plumb.toml](plumb.toml)) |
| Valid local Markdown links (`DOC001`), known `just` recipes (`DOC002`), and valid Mermaid syntax (`DOC003`) | `just arch-check` ([plumb.toml](plumb.toml)) |
| Code formatting, lint rules, and engine, rule, baseline, and SARIF 2.1.0 tests | `just format-check`, `just lint`, `just test` |
