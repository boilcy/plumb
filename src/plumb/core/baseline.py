"""Subject-fingerprinted violation baseline persistence and multiset matching (schema v2)."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from plumb.core.glob import PlumbConfigError
from plumb.core.model import BaselineEntry, Diagnostic, ViolationBaseline

BASELINE_SCHEMA_VERSION = 2


def diagnostic_fingerprint(diag: Diagnostic) -> str:
    """Return a deterministic 16-char hex SHA-256 fingerprint using stable diagnostic identity."""
    payload = f"{diag.code}\0{diag.path}\0{diag.subject or diag.message}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _sort_key(e: BaselineEntry) -> tuple[str, str, str, str, str]:
    return (e.code, e.path, e.fingerprint, e.subject, e.message)


def baseline_from_diagnostics(diagnostics: Sequence[Diagnostic]) -> ViolationBaseline:
    """Create a sorted schema_version=2 ViolationBaseline from diagnostics."""
    entries = sorted(
        (
            BaselineEntry(d.code, d.path, d.subject, diagnostic_fingerprint(d), d.message)
            for d in diagnostics
        ),
        key=_sort_key,
    )
    return ViolationBaseline(BASELINE_SCHEMA_VERSION, tuple(entries))


def load_baseline(path: Path) -> ViolationBaseline:
    """Load and validate a schema_version=2 ViolationBaseline JSON file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PlumbConfigError(f"Failed to load baseline file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise PlumbConfigError(f"Baseline file {path} must contain a JSON object")
    ver = data.get("schema_version")
    if isinstance(ver, bool) or not isinstance(ver, int) or ver != BASELINE_SCHEMA_VERSION:
        raise PlumbConfigError(
            f"Unsupported baseline schema_version in {path}: {ver!r} "
            f"(expected {BASELINE_SCHEMA_VERSION}; re-run 'plumb freeze' to regenerate)"
        )
    raw = data.get("entries")
    if not isinstance(raw, list):
        raise PlumbConfigError(f"Baseline file {path}: 'entries' must be a list")
    entries: list[BaselineEntry] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise PlumbConfigError(f"Baseline file {path}: entries[{i}] must be an object")
        code, ep, subj, fp, msg = (
            item.get(k) for k in ("code", "path", "subject", "fingerprint", "message")
        )
        if not isinstance(code, str) or not code or not isinstance(fp, str) or not fp:
            raise PlumbConfigError(
                f"Baseline file {path}: entries[{i}] requires non-empty 'code' and 'fingerprint'"
            )
        if not all(isinstance(v, str) for v in (ep, subj, msg)):
            raise PlumbConfigError(
                f"Baseline file {path}: entries[{i}] 'path', 'subject', 'message' must be strings"
            )
        entries.append(BaselineEntry(code, ep, subj, fp, msg))
    entries.sort(key=_sort_key)
    return ViolationBaseline(ver, tuple(entries))


def save_baseline(baseline: ViolationBaseline, path: Path) -> None:
    """Write a ViolationBaseline as deterministic pretty JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": baseline.schema_version,
        "entries": [asdict(e) for e in sorted(baseline.entries, key=_sort_key)],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def apply_baseline(
    diagnostics: Sequence[Diagnostic],
    baseline: ViolationBaseline,
    *,
    active_codes: Iterable[str] | None = None,
) -> tuple[tuple[Diagnostic, ...], tuple[Diagnostic, ...], tuple[BaselineEntry, ...]]:
    """Partition diagnostics against a baseline using multiset matching."""
    active_set = frozenset(active_codes) if active_codes is not None else None
    remaining: dict[tuple[str, str, str], deque[int]] = {}
    for idx, entry in enumerate(baseline.entries):
        remaining.setdefault((entry.code, entry.path, entry.fingerprint), deque()).append(idx)
    matched: set[int] = set()
    new_d, frozen_d = [], []
    for d in diagnostics:
        bucket = remaining.get((d.code, d.path, diagnostic_fingerprint(d)))
        if bucket:
            matched.add(bucket.popleft())
            frozen_d.append(d)
        else:
            new_d.append(d)
    resolved = tuple(
        e
        for i, e in enumerate(baseline.entries)
        if i not in matched and (active_set is None or e.code in active_set)
    )
    return tuple(new_d), tuple(frozen_d), resolved


def shrink_baseline(
    baseline: ViolationBaseline,
    frozen: Sequence[Diagnostic],
    *,
    active_codes: Iterable[str] | None = None,
) -> ViolationBaseline:
    """Return a shrunk baseline retaining still-frozen diagnostics and unselected rule codes."""
    shrunk = baseline_from_diagnostics(frozen)
    if active_codes is None:
        return shrunk
    selected = frozenset(active_codes)
    kept = tuple(e for e in baseline.entries if e.code not in selected)
    if not kept:
        return shrunk
    merged = sorted((*shrunk.entries, *kept), key=_sort_key)
    return ViolationBaseline(baseline.schema_version, tuple(merged))
