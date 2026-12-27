"""POSIX path normalization and glob matching where '*' never crosses '/'."""

from __future__ import annotations

from functools import lru_cache
import re


class PlumbConfigError(ValueError):
    """Raised when engine registrations, configs, globs, baselines, or dependencies are invalid."""


def normalize_rel_path(path: str) -> str:
    """Normalize a repository-relative POSIX path without leading/trailing slashes."""
    cleaned = path.replace("\\", "/").strip("/")
    if not cleaned or cleaned == ".":
        return ""
    parts = [part for part in cleaned.split("/") if part and part != "."]
    return "/".join(parts)


def has_glob_meta(pattern: str) -> bool:
    """Return True if pattern contains POSIX glob metacharacters ('*', '?', or '[')."""
    return any(ch in pattern for ch in "*?[")


def is_under_path(path: str, prefix: str) -> bool:
    """Return True if normalized POSIX path equals or is nested under prefix."""
    norm_prefix = normalize_rel_path(prefix)
    if not norm_prefix:
        return True
    norm_path = normalize_rel_path(path)
    return norm_path == norm_prefix or norm_path.startswith(f"{norm_prefix}/")


@lru_cache(maxsize=1024)
def compile_posix_glob(pattern: str) -> re.Pattern[str]:
    """Compile a POSIX path glob into a regex where '*', '?', and '[...]' never cross '/'."""
    out: list[str] = ["^"]
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
                    out.append("(?:.+/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pattern[j] in ("!", "^"):
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape(ch))
                i += 1
            else:
                inner = pattern[i + 1 : j]
                negated = inner.startswith(("!", "^"))
                body = inner[1:] if negated else inner
                body = body.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
                if negated:
                    if body.startswith("-"):
                        body = "\\" + body
                    out.append(f"[^/{body}]")
                else:
                    out.append(f"(?!/)[{body}]")
                i = j + 1
        elif ch == "/" and pattern[i : i + 3] == "/**" and i + 3 == n:
            out.append("/.+")
            i += 3
        else:
            out.append(re.escape(ch))
            i += 1
    out.append("$")
    try:
        return re.compile("".join(out))
    except re.error as exc:
        raise PlumbConfigError(f"Invalid glob pattern {pattern!r}: {exc}") from exc


def match_posix_glob(rel_path: str, pattern: str) -> bool:
    """Match a POSIX relative path against a glob pattern where '*' does not cross '/'."""
    norm_path = rel_path.strip("/")
    norm_pat = pattern.strip("/")
    if not norm_pat:
        return False
    return compile_posix_glob(norm_pat).match(norm_path) is not None
