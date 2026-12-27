"""Shared parameter validation and rule construction helpers for L3 rules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import re
from typing import Any

from plumb.core.glob import PlumbConfigError, compile_posix_glob
from plumb.core.model import Diagnostic, FactReader, FileScope, Rule, RuleScope, Severity

_VALID_SEVERITIES = frozenset({"error", "warning", "note"})


def compile_regex(pattern: str, *, param_name: str) -> re.Pattern[str]:
    """Compile a regex pattern, converting re.error into PlumbConfigError."""
    if not isinstance(pattern, str) or not pattern:
        raise PlumbConfigError(f"Parameter {param_name!r} must contain non-empty regex strings")
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise PlumbConfigError(f"Invalid regex for {param_name!r} ({pattern!r}): {exc}") from exc


def require_str_list(val: Any, name: str, *, non_empty: bool = False) -> tuple[str, ...]:
    """Validate that val is a list/tuple of strings (never a bare string)."""
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
        raise PlumbConfigError(f"Parameter {name!r} must be a list of strings")
    if not all(isinstance(x, str) for x in val):
        raise PlumbConfigError(f"Parameter {name!r} entries must be strings")
    out = tuple(val)
    if non_empty and not out:
        raise PlumbConfigError(f"Parameter {name!r} must not be empty")
    return out


def parse_severity(severity: Any) -> Severity:
    if not isinstance(severity, str) or severity not in _VALID_SEVERITIES:
        raise PlumbConfigError(f"Invalid severity {severity!r} (expected: error, warning, note)")
    return severity  # type: ignore[return-value]


def require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise PlumbConfigError(f"Parameter {name!r} must be a boolean")
    return val


def require_int(val: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise PlumbConfigError(f"Parameter {name!r} must be an integer")
    if minimum is not None and val < minimum:
        raise PlumbConfigError(f"Parameter {name!r} must be >= {minimum}")
    return val


def parse_scope(
    *,
    under: str | None = None,
    include_globs: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
) -> FileScope | None:
    """Validate FileScope parameters and pre-compile globs for fail-fast config errors."""
    if under is not None and not isinstance(under, str):
        raise PlumbConfigError("Parameter 'under' must be a string")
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
    desc, rat, hint = kw.pop("description", ""), kw.pop("rationale", ""), kw.pop("fix_hint", "")
    for n, v in (("description", desc), ("rationale", rat), ("fix_hint", hint)):
        if not isinstance(v, str):
            raise PlumbConfigError(f"Parameter {n!r} must be a string")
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
