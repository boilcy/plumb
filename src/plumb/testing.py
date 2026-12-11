"""Pytest-friendly helpers for testing plumb rules with minimal boilerplate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from plumb.core.types import RunResult


def make_repo(tmp_path: Path, files: Mapping[str, str | bytes]) -> Path:
    """Materialize a synthetic repository tree under tmp_path and return its root."""
    root = tmp_path / "repo"
    root.mkdir(parents=True, exist_ok=True)
    for rel_path, content in files.items():
        full = root / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            full.write_bytes(content)
        else:
            full.write_text(content, encoding="utf-8")
    return root


def assert_diagnostics(
    result: RunResult,
    expected: Sequence[tuple[str, str, str]],
) -> None:
    """Assert exact diagnostic count and match each (code, location, message_substring).

    ``location`` matches either ``diag.path`` or ``f"{diag.path}:{diag.line}"``.
    """
    actual = list(result.diagnostics)
    unmatched_expected: list[tuple[str, str, str]] = []
    remaining = list(actual)

    for exp_code, exp_loc, exp_msg in expected:
        found_idx: int | None = None
        for idx, diag in enumerate(remaining):
            loc_with_line = f"{diag.path}:{diag.line}" if diag.line is not None else diag.path
            loc_ok = exp_loc in (diag.path, loc_with_line)
            if diag.code == exp_code and loc_ok and exp_msg in diag.message:
                found_idx = idx
                break
        if found_idx is None:
            unmatched_expected.append((exp_code, exp_loc, exp_msg))
        else:
            remaining.pop(found_idx)

    if unmatched_expected or remaining:
        lines = ["Diagnostic mismatch:"]
        if unmatched_expected:
            lines.append("  Missing expected diagnostics:")
            for item in unmatched_expected:
                lines.append(f"    - {item!r}")
        if remaining:
            lines.append("  Unexpected actual diagnostics:")
            for diag in remaining:
                lines.append(f"    + {diag.format_text()}")
        raise AssertionError("\n".join(lines))
