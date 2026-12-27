"""Shared rule scope, metadata, allow-marker, and construction helpers for L3 rules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from plumb.core.glob import PlumbConfigError, compile_posix_glob
from plumb.core.model import Diagnostic, FactReader, FileScope, Rule, RuleScope, Severity
from plumb.core.validate import (
    require_bool,
    require_choice,
    require_str,
    require_str_list,
)

_VALID_SEVERITIES = frozenset({"error", "warning", "note"})


def parse_severity(severity: Any) -> Severity:
    return require_choice(severity, "severity", _VALID_SEVERITIES)  # type: ignore[return-value]


def has_allow_marker(lines: Sequence[str], line_no: int, marker: str, window: int) -> bool:
    """Return True if marker appears on line_no or within the preceding ``window`` lines."""
    start = max(0, line_no - 1 - window)
    return any(marker in line for line in lines[start:line_no])


def parse_scope(
    *,
    under: str | None = None,
    include_globs: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
) -> FileScope | None:
    """Validate FileScope parameters and pre-compile globs for fail-fast config errors."""
    if under is not None:
        require_str(under, "under", non_empty=False)
    inc = require_str_list(include_globs, "include_globs")
    exc = require_str_list(exclude_globs, "exclude_globs")
    for pat in (*inc, *exc):
        compile_posix_glob(pat.strip("/"))
    return None if (under is None and not inc and not exc) else FileScope(under, inc, exc)


def pop_scope(kw: dict[str, Any]) -> FileScope | None:
    return parse_scope(
        under=kw.pop("under", None),
        include_globs=kw.pop("include_globs", ()),
        exclude_globs=kw.pop("exclude_globs", ()),
    )


def pop_meta(kw: dict[str, Any]) -> tuple[str, str, str, Severity, bool]:
    desc = require_str(kw.pop("description", ""), "description", non_empty=False)
    rat = require_str(kw.pop("rationale", ""), "rationale", non_empty=False)
    hint = require_str(kw.pop("fix_hint", ""), "fix_hint", non_empty=False)
    return (
        desc,
        rat,
        hint,
        parse_severity(kw.pop("severity", "error")),
        require_bool(kw.pop("allow_empty", False), "allow_empty"),
    )


def make_rule(
    id: str,
    code: str,
    default_desc: str,
    requires: tuple[str, ...],
    fn: Callable[[FactReader], Sequence[Diagnostic]],
    kw: dict[str, Any] | None = None,
    *,
    meta: tuple[str, str, str, Severity, bool] | None = None,
    scope: RuleScope = "repo",
    file_scope: FileScope | None = None,
    negative_existence: bool = False,
) -> Rule:
    """Build a Rule from popped/validated metadata, strictly rejecting any leftover keys in kw."""
    if meta is None:
        assert kw is not None
        meta = pop_meta(kw)
    if kw:
        raise PlumbConfigError(f"Unknown rule parameter(s): {', '.join(sorted(kw))}")
    desc, rat, hint, sev, allow_empty = meta
    return Rule(
        id,
        code,
        desc or default_desc,
        requires,
        fn,
        scope,
        file_scope,
        sev,
        allow_empty,
        negative_existence,
        rat,
        hint,
    )
