uv := "uv run"

[private]
default:
    @just --list

# Install development dependencies into .venv
[group('env')]
sync:
    uv sync

# Run unit tests
[group('test')]
test:
    {{uv}} pytest -q

# Format Python files
[group('quality')]
format:
    {{uv}} ruff format .

# Check Python formatting
[group('quality')]
format-check:
    {{uv}} ruff format --check .

# Lint Python files
[group('quality')]
lint:
    {{uv}} ruff check .

# Run plumb self-checks against plumb.toml
[group('quality')]
arch-check:
    {{uv}} plumb check --audit-rules --fail-on warning

# Run formatting, lint, self-checks, and tests
[group('quality')]
check: format-check lint arch-check test

# Build pure-Python wheel and sdist into dist/
[group('build')]
build:
    uv build
