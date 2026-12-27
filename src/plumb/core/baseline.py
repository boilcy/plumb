"""ArchUnit FreezingArchRule-style ViolationStore baseline persistence and matching."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from plumb.core.types import Diagnostic, PlumbConfigError

BASELINE_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class BaselineEntry:
    """Single frozen violation entry stored in a ViolationBaseline."""

    code: str
    path: str
    fingerprint: str
    message: str


@dataclass(frozen=True, slots=True)
class ViolationBaseline:
    """Deterministic snapshot of frozen architecture violations."""

    schema_version: int = BASELINE_SCHEMA_VERSION
    entries: tuple[BaselineEntry, ...] = ()


def diagnostic_fingerprint(diag: Diagnostic) -> str:
    """Return a deterministic 16-char lowercase hex SHA-256 fingerprint for a diagnostic.

    Intentionally excludes line and column numbers so edits above a violation do not churn
    committed baselines.
    """
    payload = f"{diag.code}\0{diag.path}\0{diag.message}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def baseline_from_diagnostics(diagnostics: Sequence[Diagnostic]) -> ViolationBaseline:
    """Create a sorted ViolationBaseline from an iterable of diagnostics."""
    entries = [
        BaselineEntry(
            code=diag.code,
            path=diag.path,
            fingerprint=diagnostic_fingerprint(diag),
            message=diag.message,
        )
        for diag in diagnostics
    ]
    entries.sort(key=lambda e: (e.code, e.path, e.fingerprint, e.message))
    return ViolationBaseline(
        schema_version=BASELINE_SCHEMA_VERSION,
        entries=tuple(entries),
    )


def load_baseline(path: Path) -> ViolationBaseline:
    """Load and validate a ViolationBaseline JSON file."""
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PlumbConfigError(f"Failed to read baseline file {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise PlumbConfigError(f"Baseline file {path} is not valid UTF-8: {exc}") from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise PlumbConfigError(f"Invalid baseline JSON in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise PlumbConfigError(f"Baseline file {path} must contain a JSON object")

    schema_version = data.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != BASELINE_SCHEMA_VERSION
    ):
        raise PlumbConfigError(
            f"Unsupported baseline schema_version in {path}: {schema_version!r} "
            f"(expected {BASELINE_SCHEMA_VERSION})"
        )

    raw_entries = data.get("entries")
    if not isinstance(raw_entries, list):
        raise PlumbConfigError(f"Baseline file {path}: 'entries' must be a list")

    entries: list[BaselineEntry] = []
    for idx, item in enumerate(raw_entries):
        if not isinstance(item, dict):
            raise PlumbConfigError(f"Baseline file {path}: entries[{idx}] must be an object")
        code = item.get("code")
        entry_path = item.get("path")
        fingerprint = item.get("fingerprint")
        message = item.get("message")
        if not isinstance(code, str) or not code:
            raise PlumbConfigError(
                f"Baseline file {path}: entries[{idx}].code must be a non-empty string"
            )
        if not isinstance(entry_path, str):
            raise PlumbConfigError(f"Baseline file {path}: entries[{idx}].path must be a string")
        if not isinstance(fingerprint, str) or not fingerprint:
            raise PlumbConfigError(
                f"Baseline file {path}: entries[{idx}].fingerprint must be a non-empty string"
            )
        if not isinstance(message, str):
            raise PlumbConfigError(f"Baseline file {path}: entries[{idx}].message must be a string")
        entries.append(
            BaselineEntry(
                code=code,
                path=entry_path,
                fingerprint=fingerprint,
                message=message,
            )
        )

    entries.sort(key=lambda e: (e.code, e.path, e.fingerprint, e.message))
    return ViolationBaseline(schema_version=schema_version, entries=tuple(entries))


def save_baseline(baseline: ViolationBaseline, path: Path) -> None:
    """Write a ViolationBaseline as deterministic pretty JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sorted_entries = sorted(
        baseline.entries,
        key=lambda e: (e.code, e.path, e.fingerprint, e.message),
    )
    payload = {
        "schema_version": baseline.schema_version,
        "entries": [
            {
                "code": entry.code,
                "path": entry.path,
                "fingerprint": entry.fingerprint,
                "message": entry.message,
            }
            for entry in sorted_entries
        ],
    }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def apply_baseline(
    diagnostics: Sequence[Diagnostic],
    baseline: ViolationBaseline,
    *,
    active_codes: Iterable[str] | None = None,
) -> tuple[tuple[Diagnostic, ...], tuple[Diagnostic, ...], tuple[BaselineEntry, ...]]:
    """Partition diagnostics against a baseline using multiset matching.

    Returns ``(new_diagnostics, frozen_diagnostics, resolved_entries)`` where each baseline entry
    is matched at most once by ``(code, path, fingerprint)``. When ``active_codes`` is provided,
    only unmatched baseline entries whose code is in ``active_codes`` are reported as resolved.
    """
    active_code_set = frozenset(active_codes) if active_codes is not None else None
    remaining_by_key: dict[tuple[str, str, str], deque[int]] = {}
    for idx, entry in enumerate(baseline.entries):
        key = (entry.code, entry.path, entry.fingerprint)
        remaining_by_key.setdefault(key, deque()).append(idx)

    matched_indices: set[int] = set()
    new_diags: list[Diagnostic] = []
    frozen_diags: list[Diagnostic] = []

    for diag in diagnostics:
        key = (diag.code, diag.path, diagnostic_fingerprint(diag))
        bucket = remaining_by_key.get(key)
        if bucket:
            matched_indices.add(bucket.popleft())
            frozen_diags.append(diag)
        else:
            new_diags.append(diag)

    resolved_entries = tuple(
        entry
        for idx, entry in enumerate(baseline.entries)
        if idx not in matched_indices and (active_code_set is None or entry.code in active_code_set)
    )
    return tuple(new_diags), tuple(frozen_diags), resolved_entries
