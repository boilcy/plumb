# plumb

Standalone pure-Python architecture conformance engine.

## Commands

- `just sync` (`uv sync`), `just check` (format, lint, `plumb check`, `pytest`), `just build` (pure-Python wheel into `dist/`).

## Judgment calls & non-goals

- Keep core zero-dep Python 3.11+ stdlib (`py3-none-any`); never couple to domain frameworks (ROS 2, ML libs, etc.) or specific repository layouts (put repo-specific checks in consumer plugins).
- Non-goals: no interprocedural dataflow solver and no custom query DSL; use TOML config for standard rules and Python functions for custom rules.

## Enforced rules

| Boundary / invariant | Enforcer |
| --- | --- |
| Stdlib-only core & acyclic shearing layers (`PLUMB001`–`PLUMB008`) | `just arch-check` (`plumb.toml`) |
| Format, lint, and SARIF 2.1.0 / engine contracts | `just format-check`, `just lint`, `just test` |
| First-party Markdown links & `just` recipes (`DOC001`–`DOC002`) | `just arch-check` (`plumb.toml`) |
