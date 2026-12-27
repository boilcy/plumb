"""Shared L1 parameter and configuration validation helpers (stdlib only)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import re
from typing import Any

from plumb.core.glob import PlumbConfigError


def compile_regex(pattern: Any, *, param_name: str) -> re.Pattern[str]:
    """Compile a regex pattern, converting invalid types or syntax into PlumbConfigError."""
    if not isinstance(pattern, str) or not pattern:
        raise PlumbConfigError(f"Parameter {param_name!r} must contain non-empty regex strings")
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise PlumbConfigError(f"Invalid regex for {param_name!r} ({pattern!r}): {exc}") from exc


def require_str(val: Any, name: str, *, non_empty: bool = True, strip: bool = False) -> str:
    """Validate that val is a string (and optionally non-empty/non-blank)."""
    if not isinstance(val, str):
        raise PlumbConfigError(f"Parameter {name!r} must be a string")
    if non_empty and not val.strip():
        raise PlumbConfigError(f"Parameter {name!r} must be a non-empty string")
    return val.strip() if strip else val


def require_str_list(
    val: Any,
    name: str,
    *,
    non_empty: bool = False,
    allow_blank: bool = True,
    allowed: Collection[str] = (),
) -> tuple[str, ...]:
    """Validate that val is a sequence of strings (never a bare string or bytes)."""
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
        raise PlumbConfigError(f"Parameter {name!r} must be a list of strings")
    if not all(isinstance(x, str) for x in val):
        raise PlumbConfigError(f"Parameter {name!r} entries must be strings")
    out = tuple(val)
    if non_empty and not out:
        raise PlumbConfigError(f"Parameter {name!r} must not be empty")
    if not allow_blank and any(not x.strip() for x in out):
        raise PlumbConfigError(f"Parameter {name!r} must not contain empty strings")
    if allowed and (bad := [x for x in out if x not in allowed]):
        raise PlumbConfigError(f"Invalid value(s) for {name!r}: {bad}")
    return out


def require_bool(val: Any, name: str) -> bool:
    """Validate that val is strictly a bool."""
    if not isinstance(val, bool):
        raise PlumbConfigError(f"Parameter {name!r} must be a boolean")
    return val


def require_int(val: Any, name: str, *, minimum: int | None = None) -> int:
    """Validate that val is an int (excluding bool) with optional lower bound."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise PlumbConfigError(f"Parameter {name!r} must be an integer")
    if minimum is not None and val < minimum:
        raise PlumbConfigError(f"Parameter {name!r} must be >= {minimum}")
    return val


def require_choice(val: Any, name: str, choices: Collection[str]) -> str:
    """Validate that val is a string in choices."""
    if not isinstance(val, str) or val not in choices:
        raise PlumbConfigError(
            f"Invalid {name} {val!r} (expected one of: {', '.join(sorted(choices))})"
        )
    return val


def require_mapping(
    val: Any,
    name: str,
    *,
    allowed_keys: Collection[str] | None = None,
    key_label: str = "key",
) -> Mapping[str, Any]:
    """Validate that val is a mapping and optionally reject unknown keys."""
    if not isinstance(val, Mapping):
        raise PlumbConfigError(f"{name} must be a table/mapping")
    if allowed_keys is not None and (unknown := sorted(set(val) - set(allowed_keys))):
        raise PlumbConfigError(f"Unknown {key_label}(s) in {name}: {', '.join(unknown)}")
    return val
